# YouTube Transcript Fetcher

Simple script to pull transcripts for recent videos on specific YouTube channels.

## Setup
1) Create/activate your virtualenv.
2) Install deps: `pip install -r requirements.txt`
3) Export your YouTube Data API key: `export YT_API_KEY=your_api_key_here`

## Usage
Fetch recent videos (default 14 days back, max 10 per channel) and print transcript previews. You can supply channel IDs, @handles, or full channel URLs.
```
python analyzer.py \
  --channel https://www.youtube.com/@WarriorTrading/ \
  --channel UCnMn36GT_H0X-w5_ckLtlgQ
```

Options:
- `--days-back N` : how far back to search (default 14)
- `--max-results N` : max videos per channel (default 10)
- `--output transcripts.json` : write full results to JSON

If a video has no transcript available, the script notes the reason.

### Built-in channel list
The function `default_channels()` in `analyzer.py` returns a starter set of four trading/stock channels if you want to import and reuse it in your own code.

## Step-by-step pipeline
### 1) Fetch transcripts to disk
```
python fetch_transcripts.py \
  --channel https://www.youtube.com/@WarriorTrading/ \
  --days-back 14 \
  --max-results 10 \
  --out-dir data/transcripts
```
Outputs:
- `data/transcripts/metadata.json` (video metadata + transcript availability)
- One `.txt` per video with the transcript (when available)

### 2) Process transcripts into a ticker table
```
python process_transcripts.py \
  --transcript-dir data/transcripts \
  --metadata data/transcripts/metadata.json \
  --output data/ticker_mentions.csv
```
This extracts:
- Tickers mentioned (simple heuristics)
- Mention counts
- VADER sentiment score (compound) over the transcript
- Price context via yfinance: price at/near video date, prior close, 52-week high/low, and distance to those levels.

### 3) ML correlation experiment (optional)
`ml_analysis.py` still runs end-to-end (fetch + returns + TF-IDF baseline) if you want a quick experiment.
