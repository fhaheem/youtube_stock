"""
Analyze transcripts for ticker mentions, named entities, and sentiment weights.

Input:
- Transcript .txt files in a directory (e.g., data/transcripts).
- Optional metadata.json for channel/video info (from fetch_transcripts.py).

Output:
- CSV with columns: ticker, mention_count, avg_weight, sentiment_counts, source_video_ids.

Sentiment model:
- Uses a RoBERTa sentiment pipeline (cardiffnlp/twitter-roberta-base-sentiment-latest).
- Maps labels to weights: negative=0.0, neutral=0.5, positive=1.0.

Usage:
    python analyze_mentions.py \
      --transcript-dir data/transcripts \
      --metadata data/transcripts/metadata.json \
      --output data/ticker_weights.csv
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd
from tqdm import tqdm
from transformers import pipeline


@dataclass
class MentionRecord:
    ticker: str
    sentiment_label: str
    weight: float
    video_id: Optional[str]


SENTIMENT_WEIGHTS = {
    "negative": 0.0,
    "neutral": 0.5,
    "positive": 1.0,
}


def load_metadata(path: Path) -> Dict[str, dict]:
    if not path.exists():
        return {}
    entries = json.loads(path.read_text(encoding="utf-8"))
    return {e["video_id"]: e for e in entries if "video_id" in e}


def detect_tickers(text: str, allowlist: Optional[Iterable[str]] = None) -> List[str]:
    allowset = set(t.upper() for t in allowlist) if allowlist else None
    tokens = re.findall(r"[A-Za-z]{2,5}", text.upper())
    tickers: List[str] = []
    seen = set()
    for tok in tokens:
        if allowset is not None and tok not in allowset:
            continue
        if 2 <= len(tok) <= 5 and tok.isalpha() and tok not in seen:
            tickers.append(tok)
            seen.add(tok)
    return tickers


def sentiment_pipeline(model_name: str = "cardiffnlp/twitter-roberta-base-sentiment-latest"):
    return pipeline("sentiment-analysis", model=model_name, tokenizer=model_name)


def split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[\.\!\?])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def analyze_transcripts(
    transcript_dir: Path,
    metadata: Dict[str, dict],
    allowlist: Optional[List[str]] = None,
    model_name: str = "cardiffnlp/twitter-roberta-base-sentiment-latest",
) -> pd.DataFrame:
    nlp = sentiment_pipeline(model_name=model_name)
    records: List[MentionRecord] = []

    for path in tqdm(list(transcript_dir.glob("*.txt")), desc="Analyzing transcripts"):
        text = path.read_text(encoding="utf-8")
        video_id = path.stem
        tickers = detect_tickers(text, allowlist=allowlist)
        if not tickers:
            continue
        sentences = split_sentences(text)
        # Sentiment per sentence once, reused for tickers found in that sentence.
        sent_labels = {}
        for sent in sentences:
            try:
                res = nlp(sent[:512])[0]  # truncate to 512 chars for speed
                label = res["label"].lower()
                score = res.get("score", 0.5)
                # Normalize to our three labels if needed.
                if "neg" in label:
                    norm = "negative"
                elif "pos" in label:
                    norm = "positive"
                else:
                    norm = "neutral"
                sent_labels[sent] = SENTIMENT_WEIGHTS.get(norm, 0.5)
            except Exception:
                sent_labels[sent] = 0.5

        for sent, weight in sent_labels.items():
            for ticker in tickers:
                if re.search(rf"\b{re.escape(ticker)}\b", sent.upper()):
                    records.append(MentionRecord(ticker=ticker, sentiment_label="", weight=weight, video_id=video_id))

    if not records:
        return pd.DataFrame(
            columns=[
                "ticker",
                "mention_count",
                "avg_weight",
                "weight_sum",
                "video_ids",
            ]
        )

    agg = defaultdict(lambda: {"weights": [], "videos": set()})
    for rec in records:
        agg[rec.ticker]["weights"].append(rec.weight)
        if rec.video_id:
            agg[rec.ticker]["videos"].add(rec.video_id)

    rows = []
    for ticker, data in agg.items():
        weights = data["weights"]
        rows.append(
            {
                "ticker": ticker,
                "mention_count": len(weights),
                "avg_weight": sum(weights) / len(weights),
                "weight_sum": sum(weights),
                "video_ids": ",".join(sorted(data["videos"])),
            }
        )
    return pd.DataFrame(rows).sort_values(by="weight_sum", ascending=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="NER + sentiment weighting for ticker mentions in transcripts.")
    parser.add_argument("--transcript-dir", default="data/transcripts", help="Directory with transcript .txt files")
    parser.add_argument("--metadata", default="data/transcripts/metadata.json", help="Metadata JSON (optional)")
    parser.add_argument("--output", default="data/ticker_weights.csv", help="Output CSV path")
    parser.add_argument("--model", default="cardiffnlp/twitter-roberta-base-sentiment-latest", help="HF sentiment model")
    parser.add_argument(
        "--allowlist",
        nargs="*",
        help="Optional ticker allowlist (space separated). Overrides --ticker-file if both provided.",
    )
    parser.add_argument(
        "--ticker-file",
        help="Path to a file with one ticker per line to constrain detection (recommended to avoid false positives).",
    )
    args = parser.parse_args()

    transcript_dir = Path(args.transcript_dir)
    meta = load_metadata(Path(args.metadata))
    allowlist: Optional[List[str]] = None
    if args.allowlist:
        allowlist = [t.upper() for t in args.allowlist]
    elif args.ticker_file:
        allowlist = [line.strip().upper() for line in Path(args.ticker_file).read_text().splitlines() if line.strip()]

    df = analyze_transcripts(transcript_dir, meta, allowlist=allowlist, model_name=args.model)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} tickers to {out_path}")


if __name__ == "__main__":
    main()
