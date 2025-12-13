# YouTube Stock Analysis Toolkit

Pipeline to fetch weekend stock-tip YouTube videos, pull transcripts, extract ticker mentions, score sentiment, and analyze price moves.

## Setup
- Create/activate a virtualenv (e.g., `.venv`).
- Install dependencies: `pip install -r requirements.txt`
- Export your YouTube Data API key: `export YT_API_KEY=your_api_key_here`
- Recommended: add real tickers to `tickers.txt` (one per line) to avoid false positives.

## Core scripts
- `fetch_transcripts.py` — fetch recent videos and save transcripts + metadata.
- `process_transcripts.py` — extract tickers, sentiment (VADER), and price context via yfinance.
- `analyze_mentions.py` — sentiment-weighted ticker ranking using RoBERTa.
- `ml_analysis.py` — optional end-to-end experiment (fetch + returns + TF-IDF baseline).
- Tests/examples live under `tests/`:
  - `tests/yt_audio_download_test.py` — download YouTube audio with yt_dlp.
  - `tests/whisper_transcribe_test.py` — transcribe local audio with Whisper (Apple Silicon optimized).

## Step-by-step pipeline
### 1) Fetch transcripts to disk
```
python fetch_transcripts.py \
  --channel https://www.youtube.com/@WarriorTrading/ \
  --days-back 14 \
  --max-results 10 \
  --out-dir data/transcripts
```
Outputs: `data/transcripts/metadata.json` and one `.txt` per video (when available).

### 2) Process transcripts into a ticker table
```
python process_transcripts.py \
  --transcript-dir data/transcripts \
  --metadata data/transcripts/metadata.json \
  --output data/ticker_mentions.csv
```
Extracts ticker mentions, counts, VADER sentiment (compound), and price context (price at/near video date, prior close, 52-week high/low, distance to those levels).

### 2b) Sentiment-weighted ticker ranking (RoBERTa)
```
python analyze_mentions.py \
  --transcript-dir data/transcripts \
  --metadata data/transcripts/metadata.json \
  --ticker-file tickers.txt \
  --output data/ticker_weights.csv
```
Uses a RoBERTa sentiment model to score sentences containing tickers; maps sentiment to weights (negative=0, neutral=0.5, positive=1) and aggregates counts/average weight per ticker. Use `--ticker-file` (recommended) or `--allowlist` to restrict valid tickers.

### 3) Optional ML correlation experiment
```
python ml_analysis.py \
  --days-back 28 \
  --max-results 10 \
  --window-days 1 \
  --output-plot returns.png
```
Scans weekend videos, pulls transcripts, detects tickers, computes next-window returns with yfinance, and trains a TF-IDF + logistic regression baseline.

## Notes
- Whitelisting tickers (tickers.txt or `--allowlist`) is important to avoid false positives.
- YouTube transcripts can fail if IP-blocked; run from a residential IP or with a proxy if needed.
- First runs will download models (Whisper, RoBERTa) and may be slow; subsequent runs are faster.
