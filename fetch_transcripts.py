"""
Step 1: Fetch YouTube transcripts and save them to disk.

Example:
    export YT_API_KEY=your_api_key_here
    python fetch_transcripts.py --channel https://www.youtube.com/@WarriorTrading/ --days-back 14 --max-results 10 --out-dir data/transcripts
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional
from urllib.parse import urlparse

import requests
from youtube_transcript_api import (
    NoTranscriptFound,
    TranscriptsDisabled,
    YouTubeTranscriptApi,
)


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
        """Accept channel ID, URL, or @handle and return channel ID."""
        trimmed = raw.strip()
        if trimmed.startswith("UC") and len(trimmed) >= 10:
            return trimmed
        parsed = urlparse(trimmed)
        path = parsed.path or ""
        if "/channel/" in path:
            return path.split("/channel/")[1].strip("/")
        if path.startswith("/@"):
            handle = path.lstrip("/@")
            return self._search_channel_by_query(handle)
        if "/user/" in path:
            username = path.split("/user/")[1].strip("/")
            cid = self._channel_id_by_username(username)
            if cid:
                return cid
        parts = [p for p in path.split("/") if p]
        if parts:
            guess = parts[-1]
            return self._search_channel_by_query(guess)
        return self._search_channel_by_query(trimmed)

    def _channel_id_by_username(self, username: str) -> Optional[str]:
        url = "https://www.googleapis.com/youtube/v3/channels"
        params = {"part": "id", "forUsername": username, "key": self.api_key}
        resp = self.session.get(url, params=params, timeout=10)
        resp.raise_for_status()
        items = resp.json().get("items", [])
        if not items:
            return None
        return items[0]["id"]

    def _search_channel_by_query(self, query: str) -> str:
        url = "https://www.googleapis.com/youtube/v3/search"
        params = {"key": self.api_key, "part": "id", "type": "channel", "q": query, "maxResults": 1}
        resp = self.session.get(url, params=params, timeout=10)
        resp.raise_for_status()
        items = resp.json().get("items", [])
        if not items:
            raise ValueError(f"Could not resolve channel for '{query}'")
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
            for item in payload.get("items", []):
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


def default_channels() -> List[str]:
    return [
        "https://www.youtube.com/@WarriorTrading/",
        "https://www.youtube.com/@TheTradingChannel",
        "https://www.youtube.com/@OptionAlpha",
        "https://www.youtube.com/@tastytrade",
    ]


def collect_transcripts(
    channels: List[str], days_back: int, max_results: int
) -> List[VideoInfo]:
    api_key = os.getenv("YT_API_KEY")
    if not api_key:
        raise SystemExit("Set YT_API_KEY in your environment.")
    client = YouTubeClient(api_key)
    cutoff = dt.datetime.utcnow() - dt.timedelta(days=days_back)
    entries: List[VideoInfo] = []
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
            entries.append(
                VideoInfo(
                    channel_id=channel_id,
                    video_id=vid,
                    title=title,
                    published_at=published_at,
                    transcript=transcript_text,
                    transcript_error=transcript_error,
                )
            )
    return entries


def write_outputs(entries: List[VideoInfo], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta: List[Dict[str, object]] = []
    for entry in entries:
        meta.append(asdict(entry))
        if entry.transcript:
            path = out_dir / f"{entry.video_id}.txt"
            path.write_text(entry.transcript, encoding="utf-8")
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote metadata for {len(entries)} videos to {out_dir/'metadata.json'}")
    print(f"Saved transcripts for {sum(1 for e in entries if e.transcript)} videos to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch YouTube transcripts and save to files.")
    parser.add_argument("--channel", action="append", dest="channels", help="Channel ID/URL/@handle (repeatable)")
    parser.add_argument("--days-back", type=int, default=14, help="How far back to search (default 14)")
    parser.add_argument("--max-results", type=int, default=10, help="Max videos per channel (default 10)")
    parser.add_argument("--out-dir", default="data/transcripts", help="Directory to save transcripts and metadata")
    args = parser.parse_args()

    channels = args.channels or default_channels()
    entries = collect_transcripts(channels, args.days_back, args.max_results)
    write_outputs(entries, Path(args.out_dir))


if __name__ == "__main__":
    main()
