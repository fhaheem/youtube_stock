"""
Fetch YouTube transcripts for recent videos on specified channels.

Usage example:
    export YT_API_KEY=your_key_here
    python analyzer.py --channel UCjt5IPeMzTtOz2kS_BMKtuQ --days-back 14 --max-results 10 --output transcripts.json

The script:
1) Queries the YouTube Data API for recent videos on each channel.
2) Fetches transcripts (where available) via youtube-transcript-api.
3) Prints a short summary and optionally writes all transcripts to JSON.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from dataclasses import dataclass, asdict
from typing import List, Optional
from urllib.parse import urlparse

import requests
from youtube_transcript_api import NoTranscriptFound, TranscriptsDisabled, YouTubeTranscriptApi


@dataclass
class VideoInfo:
    channel_id: str
    video_id: str
    title: str
    published_at: str
    transcript: Optional[str]
    transcript_error: Optional[str]


class YouTubeClient:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.session = requests.Session()

    def resolve_channel_id(self, raw: str) -> str:
        """Accepts a channel ID, full channel URL, @handle, or custom URL and returns the channel ID."""
        trimmed = raw.strip()
        if trimmed.startswith("UC") and len(trimmed) >= 10:
            return trimmed
        # Parse URLs like https://www.youtube.com/@handle or /channel/UCxxx.
        parsed = urlparse(trimmed)
        path = parsed.path or ""
        # /channel/UCxxxx
        if "/channel/" in path:
            return path.split("/channel/")[1].strip("/")
        # /@handle
        if path.startswith("/@"):
            handle = path.lstrip("/@")
            return self._search_channel_by_query(handle)
        # /user/legacyName
        if "/user/" in path:
            username = path.split("/user/")[1].strip("/")
            cid = self._channel_id_by_username(username)
            if cid:
                return cid
        # /c/customName or anything else: search
        parts = [p for p in path.split("/") if p]
        if parts:
            guess = parts[-1]
            return self._search_channel_by_query(guess)
        # Fallback: treat original as query
        return self._search_channel_by_query(trimmed)

    def _channel_id_by_username(self, username: str) -> Optional[str]:
        url = "https://www.googleapis.com/youtube/v3/channels"
        params = {"part": "id", "forUsername": username, "key": self.api_key}
        resp = self.session.get(url, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        items = data.get("items", [])
        if not items:
            return None
        return items[0]["id"]

    def _search_channel_by_query(self, query: str) -> str:
        url = "https://www.googleapis.com/youtube/v3/search"
        params = {"key": self.api_key, "part": "id", "type": "channel", "q": query, "maxResults": 1}
        resp = self.session.get(url, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        items = data.get("items", [])
        if not items:
            raise ValueError(f"Could not resolve channel for query '{query}'")
        return items[0]["id"]["channelId"]

    def search_recent_videos(
        self, channel_id: str, published_after: dt.datetime, max_results: int = 20
    ) -> List[dict]:
        url = "https://www.googleapis.com/youtube/v3/search"
        params = {
            "key": self.api_key,
            "channelId": channel_id,
            "part": "snippet",
            "type": "video",
            "order": "date",
            "publishedAfter": published_after.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "maxResults": 50,
        }
        collected: List[dict] = []
        while True:
            resp = self.session.get(url, params=params, timeout=15)
            resp.raise_for_status()
            payload = resp.json()
            items = payload.get("items", [])
            for item in items:
                collected.append(item)
                if len(collected) >= max_results:
                    return collected
            token = payload.get("nextPageToken")
            if not token or len(collected) >= max_results:
                break
            params["pageToken"] = token
        return collected

    @staticmethod
    def fetch_transcript(video_id: str) -> str:
        api = YouTubeTranscriptApi()
        fetched = api.fetch(video_id, languages=["en"])
        return " ".join(chunk["text"] for chunk in fetched["transcript"])


def collect_transcripts(
    channels: List[str], days_back: int, max_results: int
) -> List[VideoInfo]:
    api_key = os.getenv("YT_API_KEY")
    if not api_key:
        raise SystemExit("Set YT_API_KEY in your environment.")
    client = YouTubeClient(api_key)
    cutoff = dt.datetime.utcnow() - dt.timedelta(days=days_back)
    all_entries: List[VideoInfo] = []

    for raw_channel in channels:
        try:
            channel_id = client.resolve_channel_id(raw_channel)
        except Exception as exc:
            print(f"Failed to resolve channel '{raw_channel}': {exc}")
            continue
        videos = client.search_recent_videos(channel_id, cutoff, max_results=max_results)
        for item in videos:
            vid = item["id"]["videoId"]
            snippet = item["snippet"]
            title = snippet.get("title", "")
            published_at = snippet.get("publishedAt", "")
            transcript_text: Optional[str] = None
            transcript_error: Optional[str] = None
            try:
                transcript_text = client.fetch_transcript(vid)
            except (NoTranscriptFound, TranscriptsDisabled) as exc:
                transcript_error = str(exc)
            except Exception as exc:
                transcript_error = f"unexpected: {exc}"
            all_entries.append(
                VideoInfo(
                    channel_id=channel_id,
                    video_id=vid,
                    title=title,
                    published_at=published_at,
                    transcript=transcript_text,
                    transcript_error=transcript_error,
                )
            )
    return all_entries


def default_channels() -> List[str]:
    """Return a starter set of popular trading/stock channels."""
    return [
        "https://www.youtube.com/@WarriorTrading/",
        "https://www.youtube.com/@TheTradingChannel",
        "https://www.youtube.com/@OptionAlpha",
        "https://www.youtube.com/@tastytrade",
    ]


def print_summary(entries: List[VideoInfo]) -> None:
    for entry in entries:
        print(f"{entry.title} ({entry.video_id}) - {entry.published_at} [{entry.channel_id}]")
        if entry.transcript:
            preview = entry.transcript[:200].replace("\n", " ")
            print(f"  transcript preview: {preview}...")
        else:
            print(f"  transcript unavailable: {entry.transcript_error}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch YouTube transcripts for recent channel videos.")
    parser.add_argument("--channel", action="append", dest="channels", required=True, help="YouTube channel ID")
    parser.add_argument("--days-back", type=int, default=14, help="How many days back to search (default 14)")
    parser.add_argument("--max-results", type=int, default=10, help="Max videos per channel to fetch (default 10)")
    parser.add_argument("--output", help="Optional path to write JSON transcripts")
    args = parser.parse_args()

    entries = collect_transcripts(args.channels, args.days_back, args.max_results)
    print_summary(entries)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            json.dump([asdict(e) for e in entries], fh, indent=2)
        print(f"\nWrote {len(entries)} entries to {args.output}")


if __name__ == "__main__":
    main()
