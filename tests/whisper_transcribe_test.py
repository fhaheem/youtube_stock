"""
Transcribe a local audio file using OpenAI Whisper with Apple Silicon support.

Edit AUDIO_PATH, OUTPUT_PATH, and MODEL_NAME, then run:
    python tests/whisper_transcribe_test.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from whisper import load_model

# Edit these values to your needs.
AUDIO_PATH = Path("/Users/fhaheem/Downloads/We Analyzed 100 Stocks： Here's Exactly What's Hot (And Not) This Week.m4a")
OUTPUT_PATH = Path("/Users/fhaheem/Downloads/transcript.txt")
MODEL_NAME = "base"  # options: tiny, base, small, medium, large


def pick_device() -> str:
    """Prefer Apple MPS, then CUDA, then CPU."""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def transcribe_audio(audio_path: Path, model_name: str, device: str) -> str:
    """Load Whisper model and transcribe the given audio file."""
    model = load_model(model_name, device=device)
    result = model.transcribe(str(audio_path), fp16=(device != "cpu"))
    return result.get("text", "").strip()


def main() -> None:
    if not AUDIO_PATH.exists():
        print(f"Audio file not found: {AUDIO_PATH}", file=sys.stderr)
        sys.exit(1)
    device = pick_device()
    print(f"Using device: {device}")
    try:
        text = transcribe_audio(AUDIO_PATH, model_name=MODEL_NAME, device=device)
    except Exception as exc:
        print(f"Failed to transcribe audio: {exc}", file=sys.stderr)
        sys.exit(1)
    OUTPUT_PATH.write_text(text, encoding="utf-8")
    print(f"Wrote transcript to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
