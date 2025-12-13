"""
End-to-end experiment:
1) Fetch recent YouTube videos for given channels (IDs, URLs, or @handles).
2) Pull transcripts.
3) Extract ticker-like tokens.
4) Compute next-week return for each mentioned ticker (close vs. next Monday or N trading days).
5) Train a simple ML baseline (TF-IDF + logistic regression) to see if text/metadata correlate with moves.
6) Plot return distribution.

Usage (requires YT_API_KEY and market data via yfinance):
    export YT_API_KEY=your_api_key_here
    python ml_analysis.py --days-back 28 --max-results 10 --output-plot returns.png
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import re
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from tqdm import tqdm

from analyzer import VideoInfo, collect_transcripts, default_channels

BUSINESS_DAY = pd.tseries.offsets.BusinessDay()


def parse_iso_date(date_str: str) -> dt.date:
    return dt.datetime.fromisoformat(date_str.replace("Z", "+00:00")).date()


def next_monday(date_val: dt.date) -> dt.date:
    """Return the next Monday on/after the given date."""
    weekday = date_val.weekday()
    delta = (7 - weekday) % 7
    if delta == 0:
        delta = 7
    return date_val + dt.timedelta(days=delta)


def detect_tickers(text: str, aliases: Optional[Dict[str, str]] = None) -> List[str]:
    aliases = aliases or {}
    tokens = re.findall(r"[A-Za-z]{2,5}", text.upper())
    tickers: List[str] = []
    seen = set()
    for tok in tokens:
        mapped = aliases.get(tok.lower(), tok)
        if 2 <= len(mapped) <= 5 and mapped.isalpha() and mapped not in seen:
            tickers.append(mapped)
            seen.add(mapped)
    return tickers


def monday_return(ticker: str, published_at: dt.date, window_days: int = 1, market: str = "SPY") -> Tuple[Optional[float], Optional[float]]:
    """
    Compute close-to-close return for ticker over window_days business days starting after published_at.
    Also return the market benchmark return over the same dates.
    """
    start_date = (pd.Timestamp(published_at) + BUSINESS_DAY).date()
    end_date = (pd.Timestamp(start_date) + window_days * BUSINESS_DAY).date()
    def fetch_close(symbol: str, target: dt.date) -> Optional[Tuple[dt.date, float]]:
        hist = yf.Ticker(symbol).history(start=target - dt.timedelta(days=7), end=target + dt.timedelta(days=7))
        if hist.empty:
            return None
        idx = pd.DatetimeIndex(hist.index)
        rows = hist.loc[idx.date >= target]
        if rows.empty:
            return None
        return rows.index[0].date(), float(rows.iloc[0]["Close"])

    start = fetch_close(ticker, start_date)
    end = fetch_close(ticker, end_date)
    if not start or not end:
        return None, None
    ret = (end[1] - start[1]) / start[1]

    market_ret = None
    if market:
        m_start = fetch_close(market, start_date)
        m_end = fetch_close(market, end_date)
        if m_start and m_end:
            market_ret = (m_end[1] - m_start[1]) / m_start[1]
    return ret, market_ret


def build_dataset(entries: List[VideoInfo], window_days: int = 1, market: str = "SPY") -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for entry in tqdm(entries, desc="Building dataset"):
        if not entry.transcript:
            continue
        published_date = parse_iso_date(entry.published_at)
        tickers = detect_tickers(entry.transcript)
        for ticker in tickers:
            ret, mret = monday_return(ticker, published_date, window_days=window_days, market=market)
            rows.append(
                {
                    "channel_id": entry.channel_id,
                    "video_id": entry.video_id,
                    "title": entry.title,
                    "published_at": published_date,
                    "ticker": ticker,
                    "transcript": entry.transcript,
                    "transcript_len": len(entry.transcript),
                    "return": ret,
                    "market_return": mret,
                    "alpha_return": None if ret is None or mret is None else ret - mret,
                }
            )
    if not rows:
        return pd.DataFrame(
            columns=[
                "channel_id",
                "video_id",
                "title",
                "published_at",
                "ticker",
                "transcript",
                "transcript_len",
                "return",
                "market_return",
                "alpha_return",
                "label_up",
            ]
        )
    df = pd.DataFrame(rows)
    df = df.dropna(subset=["return"]).reset_index(drop=True)
    df["label_up"] = (df["return"] > 0).astype(int)
    return df


def run_sklearn_baseline(df: pd.DataFrame) -> None:
    if df.empty:
        print("No data to train.")
        return
    text = df["transcript"].fillna("")
    y = df["label_up"].values
    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_text = tfidf.fit_transform(text)
    # Add simple numeric features.
    X_num = sparse.csr_matrix(df[["transcript_len"]].fillna(0).values)
    X = sparse.hstack([X_text, X_num], format="csr")

    # Time-based split: use 70% oldest for train, newest 30% for test.
    df_sorted = df.copy().sort_values("published_at")
    split_idx = int(len(df_sorted) * 0.7)
    train_idx = df_sorted.index[:split_idx]
    test_idx = df_sorted.index[split_idx:]
    X_train = X[train_idx]
    X_test = X[test_idx]
    y_train = y[train_idx]
    y_test = y[test_idx]

    clf = LogisticRegression(max_iter=500)
    clf.fit(X_train, y_train)
    probs = clf.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)
    auc = roc_auc_score(y_test, probs)
    print(f"\nBaseline TF-IDF + Logistic Regression")
    print(f"Test size: {len(y_test)}, AUC: {auc:.3f}")
    print(classification_report(y_test, preds, digits=3))


def plot_returns(df: pd.DataFrame, path: Optional[str]) -> None:
    if df.empty:
        print("No returns to plot.")
        return
    plt.figure(figsize=(8, 4))
    plt.hist(df["return"], bins=50, alpha=0.7, label="Ticker returns")
    if df["market_return"].notna().any():
        plt.hist(df["market_return"].dropna(), bins=50, alpha=0.5, label="Market returns")
    plt.axvline(0, color="black", linestyle="--", linewidth=1)
    plt.title("Return distribution (mention → next window)")
    plt.xlabel("Return")
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()
    if path:
        plt.savefig(path, dpi=200)
        print(f"Saved plot to {path}")
    else:
        plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Correlate YouTube ticker mentions with next-week returns.")
    parser.add_argument("--channel", action="append", dest="channels", help="Channel ID/URL/@handle (repeatable)")
    parser.add_argument("--days-back", type=int, default=28, help="How far back to fetch videos (default 28)")
    parser.add_argument("--max-results", type=int, default=10, help="Max videos per channel (default 10)")
    parser.add_argument("--window-days", type=int, default=1, help="Trading days after video for return (default 1 ~ next Monday)")
    parser.add_argument("--market", default="SPY", help="Benchmark ticker for alpha calc (default SPY)")
    parser.add_argument("--output-plot", help="Path to save return histogram (png)")
    args = parser.parse_args()

    channels = args.channels or default_channels()
    print(f"Using channels: {channels}")
    entries = collect_transcripts(channels, args.days_back, args.max_results)
    df = build_dataset(entries, window_days=args.window_days, market=args.market)

    if df.empty:
        print("No data collected. Check API key, channels, or time window.")
        return

    print(f"\nExamples collected: {len(df)} (videos x tickers)")
    print(f"Mean return: {df['return'].mean():.4f}, median: {df['return'].median():.4f}")
    if df['market_return'].notna().any():
        print(f"Mean alpha vs {args.market}: {df['alpha_return'].dropna().mean():.4f}")

    run_sklearn_baseline(df)
    plot_returns(df, args.output_plot)


if __name__ == "__main__":
    main()
