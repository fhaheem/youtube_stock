"""
Analyze YouTube stock-tip transcripts against subsequent price moves.

Requires:
  - Environment variable YT_API_KEY for YouTube Data API v3.
  - Dependencies in requirements.txt (pandas, requests, youtube-transcript-api, yfinance, tqdm).

The script searches for weekend videos from specified channels, pulls transcripts,
extracts ticker-like symbols, and measures the next week's price change.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

import pandas as pd
import requests
import yfinance as yf
from tqdm import tqdm
from youtube_transcript_api import NoTranscriptFound, TranscriptsDisabled, YouTubeTranscriptApi

BUSINESS_DAY = pd.tseries.offsets.BusinessDay()


@dataclass
class VideoHit:
    video_id: str
    title: str
    published_at: dt.datetime
    channel_id: str


@dataclass
class TickerReturn:
    ticker: str
    start_price: Optional[float]
    end_price: Optional[float]
    return_pct: Optional[float]
    start_date: Optional[dt.date]
    end_date: Optional[dt.date]
    note: str = ""


@dataclass
class VideoAnalysis:
    video: VideoHit
    tickers: List[str]
    ticker_returns: Dict[str, TickerReturn] = field(default_factory=dict)
    transcript_found: bool = True
    transcript_error: Optional[str] = None
    transcript_excerpt: str = ""


def weekend_ranges(as_of: dt.date, weeks: int) -> List[tuple[dt.datetime, dt.datetime]]:
    """Return (start, end) ranges for weekend windows for the past N weeks."""
    ranges = []
    for i in range(weeks):
        monday = as_of - dt.timedelta(days=as_of.weekday()) - dt.timedelta(weeks=i)
        saturday = dt.datetime.combine(monday - dt.timedelta(days=2), dt.time.min)
        sunday = dt.datetime.combine(monday - dt.timedelta(days=1), dt.time.max)
        ranges.append((saturday, sunday))
    return ranges


def next_business_day(date_val: dt.date) -> dt.date:
    """Next US business day (ignores market holidays)."""
    return (pd.Timestamp(date_val) + BUSINESS_DAY).date()


def detect_tickers(
    text: str,
    allowlist: Optional[Iterable[str]] = None,
    aliases: Optional[Dict[str, str]] = None,
) -> List[str]:
    """Pick likely tickers from transcript using heuristics and optional mappings."""
    aliases = aliases or {}
    allowset = set(t.upper() for t in allowlist) if allowlist else None
    words = re.findall(r"[A-Za-z]{2,5}", text.upper())
    candidates = []
    for word in words:
        ticker = aliases.get(word.lower(), word)
        if not ticker:
            continue
        if allowset and ticker not in allowset:
            continue
        if 2 <= len(ticker) <= 5 and ticker.isalpha():
            candidates.append(ticker)
    # Preserve order but drop duplicates.
    seen = set()
    unique = []
    for ticker in candidates:
        if ticker not in seen:
            unique.append(ticker)
            seen.add(ticker)
    return unique


class YouTubeClient:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.session = requests.Session()

    def search_weekend_videos(
        self, channel_id: str, start: dt.datetime, end: dt.datetime, max_results: int = 25
    ) -> List[VideoHit]:
        url = "https://www.googleapis.com/youtube/v3/search"
        params = {
            "key": self.api_key,
            "channelId": channel_id,
            "part": "snippet",
            "type": "video",
            "order": "date",
            "publishedAfter": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "publishedBefore": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "maxResults": 50,
        }
        results: List[VideoHit] = []
        while True:
            resp = self.session.get(url, params=params, timeout=10)
            resp.raise_for_status()
            data = resp.json()
            for item in data.get("items", [])[:max_results - len(results)]:
                snippet = item["snippet"]
                published_at = dt.datetime.fromisoformat(snippet["publishedAt"].replace("Z", "+00:00"))
                results.append(
                    VideoHit(
                        video_id=item["id"]["videoId"],
                        title=snippet["title"],
                        published_at=published_at,
                        channel_id=channel_id,
                    )
                )
                if len(results) >= max_results:
                    break
            next_page = data.get("nextPageToken")
            if not next_page or len(results) >= max_results:
                break
            params["pageToken"] = next_page
        return results

    @staticmethod
    def fetch_transcript(video_id: str, languages: Sequence[str] = ("en",)) -> str:
        try:
            transcript = YouTubeTranscriptApi.get_transcript(  # type: ignore[attr-defined]
                video_id, languages=list(languages)
            )
            return " ".join(chunk["text"] for chunk in transcript)
        except (NoTranscriptFound, TranscriptsDisabled) as exc:
            raise RuntimeError(str(exc)) from exc


class StockAnalyzer:
    def __init__(
        self,
        youtube_client: YouTubeClient,
        ticker_allowlist: Optional[List[str]] = None,
        ticker_aliases: Optional[Dict[str, str]] = None,
    ):
        self.youtube = youtube_client
        self.allowlist = ticker_allowlist
        self.aliases = ticker_aliases or {}

    def price_change(self, ticker: str, start_date: dt.date, window_days: int) -> TickerReturn:
        start_target = pd.Timestamp(start_date)
        end_target = (start_target + window_days * BUSINESS_DAY).date()
        history = yf.Ticker(ticker).history(
            start=(start_target - 5 * BUSINESS_DAY).date(), end=(start_target + (window_days + 7) * BUSINESS_DAY).date()
        )
        if history.empty:
            return TickerReturn(ticker, None, None, None, None, None, note="no price data")
        # Pick first session on/after start_date and first on/after end_target.
        idx = pd.DatetimeIndex(history.index)
        start_row = history.loc[idx >= start_target]
        end_row = history.loc[idx >= pd.Timestamp(end_target)]
        if start_row.empty or end_row.empty:
            return TickerReturn(ticker, None, None, None, None, None, note="window incomplete")
        start_price = float(start_row.iloc[0]["Close"])
        end_price = float(end_row.iloc[0]["Close"])
        pct = (end_price - start_price) / start_price * 100
        return TickerReturn(
            ticker=ticker,
            start_price=start_price,
            end_price=end_price,
            return_pct=pct,
            start_date=pd.Timestamp(start_row.index[0]).date(),
            end_date=pd.Timestamp(end_row.index[0]).date(),
        )

    def analyze_video(self, video: VideoHit, window_days: int) -> VideoAnalysis:
        analysis = VideoAnalysis(video=video, tickers=[])
        try:
            transcript = self.youtube.fetch_transcript(video.video_id)
        except RuntimeError as exc:
            analysis.transcript_found = False
            analysis.transcript_error = str(exc)
            return analysis
        analysis.transcript_excerpt = transcript[:200].replace("\n", " ")
        tickers = detect_tickers(transcript, allowlist=self.allowlist, aliases=self.aliases)
        analysis.tickers = tickers
        if not tickers:
            return analysis
        start_date = next_business_day(video.published_at.date())
        for ticker in tickers:
            analysis.ticker_returns[ticker] = self.price_change(ticker, start_date, window_days)
        return analysis


def analyze_channels(
    channel_ids: List[str],
    weeks: int,
    window_days: int,
    allowlist: Optional[List[str]],
    aliases: Optional[Dict[str, str]],
) -> List[VideoAnalysis]:
    api_key = os.getenv("YT_API_KEY")
    if not api_key:
        raise SystemExit("Set YT_API_KEY in your environment for YouTube Data API calls.")
    yt_client = YouTubeClient(api_key=api_key)
    analyzer = StockAnalyzer(yt_client, ticker_allowlist=allowlist, ticker_aliases=aliases)

    today = dt.date.today()
    ranges = weekend_ranges(today, weeks)
    videos: List[VideoHit] = []
    for channel_id in channel_ids:
        for start, end in ranges:
            videos.extend(yt_client.search_weekend_videos(channel_id, start, end))
    analyses: List[VideoAnalysis] = []
    for video in tqdm(videos, desc="Analyzing videos"):
        analyses.append(analyzer.analyze_video(video, window_days=window_days))
    return analyses


def print_summary(analyses: List[VideoAnalysis]) -> None:
    for entry in analyses:
        video = entry.video
        header = f"{video.title} ({video.video_id}) - {video.published_at.date()} [{video.channel_id}]"
        print(header)
        if not entry.transcript_found:
            print(f"  transcript: unavailable ({entry.transcript_error})")
            continue
        print(f"  transcript excerpt: {entry.transcript_excerpt}")
        if not entry.tickers:
            print("  tickers: none detected")
            continue
        print(f"  tickers: {', '.join(entry.tickers)}")
        for ticker, ret in entry.ticker_returns.items():
            if ret.return_pct is None:
                print(f"    {ticker}: {ret.note}")
            else:
                print(
                    f"    {ticker}: {ret.return_pct:+.2f}% "
                    f"({ret.start_price:.2f} on {ret.start_date} -> {ret.end_price:.2f} on {ret.end_date})"
                )


def parse_aliases(alias_args: Optional[List[str]]) -> Dict[str, str]:
    aliases = {}
    if not alias_args:
        return aliases
    for pair in alias_args:
        if ":" not in pair:
            raise ValueError(f"Alias must be lower:UPPER ticker, got {pair}")
        spoken, ticker = pair.split(":", 1)
        aliases[spoken.strip().lower()] = ticker.strip().upper()
    return aliases


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze stock movement after YouTube weekend tips.")
    parser.add_argument("--channel", action="append", dest="channels", help="YouTube channel ID", required=True)
    parser.add_argument("--weeks", type=int, default=8, help="Number of past weekends to scan")
    parser.add_argument("--window-days", type=int, default=5, help="Trading days after video to measure return")
    parser.add_argument(
        "--allowlist",
        nargs="*",
        help="Optional ticker allowlist (space separated). If omitted, attempts to infer tickers from uppercase words.",
    )
    parser.add_argument(
        "--alias",
        action="append",
        help="Map spoken words to tickers, format word:TICKER (e.g., tesla:TSLA). Can repeat.",
    )
    args = parser.parse_args()

    aliases = parse_aliases(args.alias)
    analyses = analyze_channels(
        channel_ids=args.channels,
        weeks=args.weeks,
        window_days=args.window_days,
        allowlist=args.allowlist,
        aliases=aliases,
    )
    print_summary(analyses)


if __name__ == "__main__":
    main()
