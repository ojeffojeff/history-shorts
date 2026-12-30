"""Paths, model names and tunables. Everything can be overridden with env vars (see .env.example)."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# --- paths -----------------------------------------------------------------
DATA_DIR = ROOT / "data"
BOOKS_DIR = DATA_DIR / "books"
SOURCES_FILE = DATA_DIR / "sources.json"
INDEX_DIR = Path(os.getenv("SHORTS_INDEX_DIR", DATA_DIR / "index"))
ASSETS_DIR = ROOT / "assets"
MUSIC_DIR = ASSETS_DIR / "music"
VIGNETTE = ASSETS_DIR / "vignette.png"
CACHE_DIR = Path(os.getenv("SHORTS_CACHE_DIR", ROOT / "cache"))
OUTPUT_DIR = Path(os.getenv("SHORTS_OUTPUT_DIR", ROOT / "output"))
EVAL_DIR = ROOT / "eval"

# --- provider & models -----------------------------------------------------
# "gemini" (free tier, the default) or "openai" (paid; picked automatically if only OPENAI_API_KEY is set).
# Gemini is reached through its OpenAI-compatible endpoint, so the same SDK calls work for both.
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
PROVIDER = os.getenv("SHORTS_PROVIDER") or (
    "openai" if os.getenv("OPENAI_API_KEY") and not os.getenv("GEMINI_API_KEY") else "gemini")
_GEMINI = PROVIDER == "gemini"

CHAT_MODEL = os.getenv("SHORTS_CHAT_MODEL", "gemini-3.1-flash-lite" if _GEMINI else "gpt-4o-mini")
JUDGE_MODEL = os.getenv("SHORTS_JUDGE_MODEL", CHAT_MODEL)
EMBED_MODEL = os.getenv("SHORTS_EMBED_MODEL", "gemini-embedding-001" if _GEMINI else "text-embedding-3-small")
EMBED_BATCH = int(os.getenv("SHORTS_EMBED_BATCH", "30" if _GEMINI else "96"))
# Gemini's free tier counts every text as one request, 100 per minute: stay a bit under it.
EMBED_PER_MINUTE = int(os.getenv("SHORTS_EMBED_PER_MINUTE", "90" if _GEMINI else "0"))
CHAT_PER_MINUTE = int(os.getenv("SHORTS_CHAT_PER_MINUTE", "12" if _GEMINI else "0"))

# Voice: "say" = the free built-in macOS voice (word timings come from synthesising sentence by
# sentence, no speech-to-text needed); "openai" = OpenAI TTS + Whisper (paid).
VOICE_ENGINE = os.getenv("SHORTS_VOICE", "openai" if PROVIDER == "openai" else "say")
SAY_VOICE = os.getenv("SHORTS_SAY_VOICE", "Daniel")
SAY_RATE = int(os.getenv("SHORTS_SAY_RATE", "185"))  # words per minute
TTS_MODEL = os.getenv("SHORTS_TTS_MODEL", "tts-1")
TTS_VOICE = os.getenv("SHORTS_TTS_VOICE", "onyx")
STT_MODEL = os.getenv("SHORTS_STT_MODEL", "whisper-1")

# --- retrieval -------------------------------------------------------------
TOP_K = int(os.getenv("SHORTS_TOP_K", "6"))
RRF_K = 60
MMR_LAMBDA = float(os.getenv("SHORTS_MMR_LAMBDA", "0.7"))
CANDIDATES = 30  # how many hits each retriever hands to fusion / MMR
# Below this best cosine similarity the library "doesn't really cover" the topic.
# Calibrated per embedding model with `python -m shorts.eval --guard`: Gemini similarities run higher
# (answerable questions >= 0.63, off-library topics <= 0.58 on the 30 + 10 eval set).
MIN_SIMILARITY = float(os.getenv("SHORTS_MIN_SIMILARITY",
                                 "0.60" if EMBED_MODEL.startswith("gemini") else "0.35"))

# --- chunking --------------------------------------------------------------
CHUNK_TARGET_TOKENS = 500
CHUNK_MAX_TOKENS = 600
CHUNK_OVERLAP = 0.15

# --- video -----------------------------------------------------------------
VIDEO_SIZE = (1080, 1920)
FPS = int(os.getenv("SHORTS_FPS", "30"))
MAX_SECONDS = 59.85
SCRIPT_MAX_WORDS = 140
N_IMAGES = 5
MUSIC_VOLUME = float(os.getenv("SHORTS_MUSIC_VOLUME", "0.12"))  # 1.0 = original track level
CROSSFADE = 1.5

# Wikimedia asks API clients to identify themselves. Set your own contact URL here if you like.
USER_AGENT = os.getenv(
    "SHORTS_USER_AGENT",
    "history-shorts/0.1 (educational video generator; python-urllib)",
)
