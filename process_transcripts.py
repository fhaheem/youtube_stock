"""
Step 2: Process transcript files to extract ticker mentions, sentiment, and price context.

Example:
    python process_transcripts.py \
      --transcript-dir data/transcripts \
      --metadata data/transcripts/metadata.json \
      --output data/ticker_mentions.csv
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import yfinance as yf
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk import download as nltk_download
from tqdm import tqdm


@dataclass
class PriceInfo:
    price_at_video: Optional[float]
    price_prev_close: Optional[float]
    price_52w_high: Optional[float]
    price_52w_low: Optional[float]
    pct_from_52w_high: Optional[float]
    pct_from_52w_low: Optional[float]
    date_at_video: Optional[dt.date]
    date_prev_close: Optional[dt.date]


def ensure_vader() -> None:
    try:
        SentimentIntensityAnalyzer()
    except LookupError:
        nltk_download("vader_lexicon")


def detect_tickers(text: str) -> List[str]:
    tokens = re.findall(r"[A-Za-z]{2,5}", text.upper())
    tickers: List[str] = []
    seen = set()
    for tok in tokens:
        if 2 <= len(tok) <= 5 and tok.isalpha() and tok not in seen:
            tickers.append(tok)
            seen.add(tok)
    return tickers


def mention_count(text: str, ticker: str) -> int:
    return len(re.findall(rf"\b{re.escape(ticker)}\b", text.upper()))


def fetch_price_info(ticker: str, published_at: dt.date) -> PriceInfo:
    start = published_at - dt.timedelta(days=400)
    history = yf.Ticker(ticker).history(start=start, end=published_at + dt.timedelta(days=7))
    if history.empty:
        return PriceInfo(None, None, None, None, None, None, None, None)

    idx = pd.DatetimeIndex(history.index)
    on_or_after = history.loc[idx.date >= published_at]
    price_at_video = float(on_or_after.iloc[0]["Close"]) if not on_or_after.empty else None
    date_at_video = on_or_after.index[0].date() if not on_or_after.empty else None

    before = history.loc[idx.date < published_at]
    price_prev_close = float(before.iloc[-1]["Close"]) if not before.empty else None
    date_prev_close = before.index[-1].date() if not before.empty else None

    price_52w_high = float(history["High"].max()) if not history.empty else None
    price_52w_low = float(history["Low"].min()) if not history.empty else None

    pct_from_high = None
    pct_from_low = None
    if price_at_video is not None and price_52w_high:
        pct_from_high = (price_at_video - price_52w_high) / price_52w_high * 100
    if price_at_video is not None and price_52w_low:
        pct_from_low = (price_at_video - price_52w_low) / price_52w_low * 100

    return PriceInfo(
        price_at_video=price_at_video,
        price_prev_close=price_prev_close,
        price_52w_high=price_52w_high,
        price_52w_low=price_52w_low,
        pct_from_52w_high=pct_from_high,
        pct_from_52w_low=pct_from_low,
        date_at_video=date_at_video,
        date_prev_close=date_prev_close,
    )


def load_metadata(path: Path) -> List[Dict[str, object]]:
    if not path.exists():
        raise FileNotFoundError(f"Metadata file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def process_transcripts(transcript_dir: Path, metadata_path: Path) -> pd.DataFrame:
    ensure_vader()
    sia = SentimentIntensityAnalyzer()
    metadata = load_metadata(metadata_path)
    rows = []
    for entry in tqdm(metadata, desc="Processing transcripts"):
        video_id = entry["video_id"]
        transcript_path = transcript_dir / f"{video_id}.txt"
        if not transcript_path.exists():
            continue
        text = transcript_path.read_text(encoding="utf-8")
        tickers = detect_tickers(text)
        if not tickers:
            continue
        sentiment = sia.polarity_scores(text)["compound"]
        published_at_raw = entry.get("published_at", "")
        try:
            published_at = dt.datetime.fromisoformat(published_at_raw.replace("Z", "+00:00")).date()
        except Exception:
            published_at = None
        for ticker in tickers:
            mentions = mention_count(text, ticker)
            price = fetch_price_info(ticker, published_at) if published_at else PriceInfo(None, None, None, None, None, None, None, None)
            rows.append(
                {
                    "channel_id": entry.get("channel_id"),
                    "video_id": video_id,
                    "title": entry.get("title"),
                    "published_at": published_at_raw,
                    "ticker": ticker,
                    "mention_count": mentions,
                    "sentiment_compound": sentiment,
                    "transcript_len": len(text),
                    "price_at_video": price.price_at_video,
                    "price_prev_close": price.price_prev_close,
                    "price_52w_high": price.price_52w_high,
                    "price_52w_low": price.price_52w_low,
                    "pct_from_52w_high": price.pct_from_52w_high,
                    "pct_from_52w_low": price.pct_from_52w_low,
                    "date_at_video": price.date_at_video,
                    "date_prev_close": price.date_prev_close,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract tickers, sentiment, and price info from transcripts.")
    parser.add_argument("--transcript-dir", default="data/transcripts", help="Directory with transcript .txt files")
    parser.add_argument("--metadata", default="data/transcripts/metadata.json", help="Metadata JSON from fetch step")
    parser.add_argument("--output", default="data/ticker_mentions.csv", help="Output CSV path")
    args = parser.parse_args()

    transcript_dir = Path(args.transcript_dir)
    metadata_path = Path(args.metadata)
    df = process_transcripts(transcript_dir, metadata_path)
    if df.empty:
        print("No ticker data produced. Check transcripts/metadata.")
        return
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} ticker rows to {out_path}")


if __name__ == "__main__":
    main()
