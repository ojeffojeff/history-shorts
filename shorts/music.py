"""Mood -> background track. Tracks live in assets/music/<mood>/ (not committed, see README)."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from . import config

MOODS = ("somber", "upbeat", "intriguing")
DEFAULT_MOOD = "intriguing"


def parse_mood(text: str) -> str:
    """Pick the mood the model named first; fall back to 'intriguing'."""
    found = [(m.start(), mood) for mood in MOODS for m in re.finditer(rf"\b{mood}\b", text.lower())]
    return min(found)[1] if found else DEFAULT_MOOD


def classify_mood(narration: str) -> str:
    from . import llm

    data = llm.chat_json(
        "Pick background music for a short history video. Reply as JSON: "
        '{"mood": "somber" | "upbeat" | "intriguing"}.',
        narration,
        temperature=0,
    )
    return parse_mood(str(data.get("mood", "")))


def pick_track(mood: str, seed: str, folder: Path | None = None) -> Path | None:
    """Deterministic choice (same topic -> same track) so cached reruns don't change the music."""
    folder = (folder or config.MUSIC_DIR) / mood
    tracks = sorted(folder.glob("*.mp3")) if folder.exists() else []
    if not tracks:
        return None
    h = int(hashlib.sha256(seed.encode()).hexdigest(), 16)
    return tracks[h % len(tracks)]
