# YouTube Stock Project

Prototype script to compare weekend YouTube stock tips against the following
week’s price moves.

## Setup
1) Create a YouTube Data API key and export it before running:
   ```
   export YT_API_KEY=your_api_key_here
   ```
2) Install dependencies:
   ```
   pip install -r requirements.txt
   ```

## Usage
Run the analyzer against one or more channel IDs:
```
python analyzer.py --channel UCxxxx1 --channel UCxxxx2 --weeks 8 --window-days 5
```
- `--weeks` scans prior weekends (Saturday/Sunday) for each channel.
- `--window-days` controls how many trading days after the video to measure.
- Use `--allowlist AAPL MSFT` to restrict detected tickers.
- Use `--alias tesla:TSLA` to map spoken names to tickers (repeatable).

### Example channels (IDs)
- Warrior Trading: `UCjt5IPeMzTtOz2kS_BMKtuQ`
- The Trading Channel: `UCnMn36GT_H0X-w5_ckLtlgQ`
- Option Alpha: `UCcYc8cAfm38u03-SHVgZFbg`
- tastytrade: `UC8Luzjrj5WGLsLyHBWZC8gw`

Example command:
```
python analyzer.py \
  --channel UCjt5IPeMzTtOz2kS_BMKtuQ \
  --channel UCnMn36GT_H0X-w5_ckLtlgQ \
  --channel UCcYc8cAfm38u03-SHVgZFbg \
  --channel UC8Luzjrj5WGLsLyHBWZC8gw \
  --weeks 8 \
  --window-days 5
```
