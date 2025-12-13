"""
Download a YouTube video as MP4.

Usage:
    python test.py --url https://www.youtube.com/watch?v=dQw4w9WgXcQ --out-dir downloads

Uses `pytube` to fetch the highest-resolution progressive MP4 stream.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pytube import YouTube


def download_mp4(url: str, out_dir: Path) -> Path:
    """
    Download the highest-resolution progressive MP4 stream for a YouTube video.
    Returns the path to the downloaded file.
    """
    yt = YouTube(url)
    stream = (
        yt.streams.filter(progressive=True, file_extension="mp4")
        .order_by("resolution")
        .desc()
        .first()
    )
    if not stream:
        raise RuntimeError("No MP4 progressive stream available for this video.")
    out_dir.mkdir(parents=True, exist_ok=True)
    return Path(stream.download(output_path=str(out_dir)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Download a YouTube video as MP4.")
    parser.add_argument("--url", required=True, help="YouTube video URL")
    parser.add_argument("--out-dir", default="downloads", help="Output directory (default: downloads)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    try:
        path = download_mp4(args.url, out_dir)
    except Exception as exc:
        print(f"Failed to download video: {exc}", file=sys.stderr)
        sys.exit(1)
    print(f"Saved MP4 to {path}")


if __name__ == "__main__":
    main()
