"""
Download YouTube audio to a local file using yt_dlp.

Edit VIDEO_URL and OUTPUT_DIR, then run:
    python tests/yt_audio_download_test.py
"""

from __future__ import annotations

import sys
from pathlib import Path

from yt_dlp import YoutubeDL

VIDEO_URL = "https://www.youtube.com/watch?v=WWybYD4wZcQ"  # edit this
OUTPUT_DIR = Path("/Users/fhaheem/Downloads/")  # edit this


def download_audio(url: str, out_dir: Path) -> Path:
    """Download best audio-only (prefers m4a) without requiring ffmpeg."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ydl_opts = {
        "format": "bestaudio[ext=m4a]/bestaudio",
        "outtmpl": str(out_dir / "%(title)s.%(ext)s"),
        "quiet": True,
        "noprogress": True,
    }
    with YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        filename = ydl.prepare_filename(info)
        return Path(filename)


def main() -> None:
    try:
        path = download_audio(VIDEO_URL, OUTPUT_DIR)
    except Exception as exc:
        print(f"Failed to download audio: {exc}", file=sys.stderr)
        sys.exit(1)
    print(f"Saved audio to {path}")


if __name__ == "__main__":
    main()
