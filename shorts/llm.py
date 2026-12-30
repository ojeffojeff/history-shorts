"""All the model calls go through here (OpenAI SDK, works for Gemini too since Gemini has an
OpenAI-compatible URL). Also keeps count of tokens so each run can print what it used, and handles
the free tier's rate limits.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import config

log = logging.getLogger(__name__)

# USD prices used for the *estimate* printed after each run. Check https://openai.com/api/pricing
PRICES = {
    "gpt-4o-mini": {"in": 0.15 / 1e6, "out": 0.60 / 1e6},
    "text-embedding-3-small": {"in": 0.02 / 1e6},
    "tts-1": {"char": 15.0 / 1e6},
    "whisper-1": {"minute": 0.006},
}


class MissingKeyError(RuntimeError):
    pass


@dataclass
class Usage:
    tokens_in: dict[str, int] = field(default_factory=dict)
    tokens_out: dict[str, int] = field(default_factory=dict)
    tts_chars: dict[str, int] = field(default_factory=dict)
    stt_seconds: dict[str, float] = field(default_factory=dict)

    def add(self, bucket: dict, model: str, amount) -> None:
        bucket[model] = bucket.get(model, 0) + amount

    def cost(self) -> float:
        total = 0.0
        for model, n in self.tokens_in.items():
            total += n * PRICES.get(model, {}).get("in", 0)
        for model, n in self.tokens_out.items():
            total += n * PRICES.get(model, {}).get("out", 0)
        for model, n in self.tts_chars.items():
            total += n * PRICES.get(model, {}).get("char", 0)
        for model, s in self.stt_seconds.items():
            total += (s / 60) * PRICES.get(model, {}).get("minute", 0)
        return total

    def summary(self) -> str:
        parts = []
        for model in sorted(set(self.tokens_in) | set(self.tokens_out)):
            parts.append(f"{model}: {self.tokens_in.get(model, 0):,} in / {self.tokens_out.get(model, 0):,} out tokens")
        for model, n in self.tts_chars.items():
            parts.append(f"{model}: {n:,} chars")
        for model, s in self.stt_seconds.items():
            parts.append(f"{model}: {s:.0f} s audio")
        if not parts:
            return "no paid API calls"
        if config.PROVIDER == "gemini" and not self.tts_chars and not self.stt_seconds:
            return "; ".join(parts) + "  ->  $0 (Gemini free tier)"
        return "; ".join(parts) + f"  ->  ~${self.cost():.4f} (estimate)"


USAGE = Usage()
_client = None


def _key_name() -> str:
    return "GEMINI_API_KEY" if config.PROVIDER == "gemini" else "OPENAI_API_KEY"


def has_key() -> bool:
    return bool(os.getenv(_key_name()))


def client():
    global _client
    if _client is None:
        if not has_key():
            raise MissingKeyError(
                f"{_key_name()} is not set. Copy .env.example to .env and put your key there "
                "(a free Gemini key comes from https://aistudio.google.com/apikey)."
            )
        from openai import OpenAI

        if config.PROVIDER == "gemini":
            # free tier has low per-minute limits: let the SDK back off and retry on 429s
            _client = OpenAI(api_key=os.environ["GEMINI_API_KEY"], base_url=config.GEMINI_BASE_URL,
                             max_retries=3)
        else:
            _client = OpenAI()
    return _client


def list_models() -> list[str]:
    return sorted(m.id for m in client().models.list())


def chat(system: str, user: str, *, model: str | None = None, temperature: float = 0.7,
         json_mode: bool = False) -> str:
    model = model or config.CHAT_MODEL
    kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
    resp = _call(_CHAT_PACER, 1, lambda: client().chat.completions.create(
        model=model,
        temperature=temperature,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        **kwargs,
    ))
    if resp.usage:
        USAGE.add(USAGE.tokens_in, model, resp.usage.prompt_tokens)
        USAGE.add(USAGE.tokens_out, model, resp.usage.completion_tokens)
    return resp.choices[0].message.content or ""


def chat_json(system: str, user: str, *, model: str | None = None, temperature: float = 0.7,
              retries: int = 2) -> dict:
    """Chat call that must return a JSON object. Retries on malformed JSON instead of guessing."""
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        raw = chat(system, user, model=model, temperature=temperature, json_mode=True)
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                return data
            last_err = ValueError(f"expected a JSON object, got {type(data).__name__}")
        except json.JSONDecodeError as e:
            last_err = e
        log.warning("model returned bad JSON (attempt %d): %s", attempt + 1, last_err)
    raise RuntimeError(f"model did not return valid JSON after {retries + 1} tries: {last_err}")


class _Pacer:
    """Sleep so that at most `limit` units go out in any 60 s window (0 = no limit)."""

    def __init__(self, limit_fn):
        self.limit_fn = limit_fn
        self.sent: deque[tuple[float, int]] = deque()

    def wait(self, n: int) -> None:
        limit = self.limit_fn()
        if not limit:
            return
        while True:
            now = time.monotonic()
            while self.sent and now - self.sent[0][0] > 60:
                self.sent.popleft()
            if sum(k for _, k in self.sent) + n <= limit:
                self.sent.append((now, n))
                return
            wait = 60 - (now - self.sent[0][0]) + 0.5
            log.info("  free-tier pacing: waiting %.0f s", wait)
            time.sleep(wait)


_EMBED_PACER = _Pacer(lambda: config.EMBED_PER_MINUTE)
_CHAT_PACER = _Pacer(lambda: config.CHAT_PER_MINUTE)


def _call(pacer: _Pacer, units: int, fn, tries: int = 6):
    """Run fn() under the pacer; on a 429 wait as long as the server asks and retry."""
    from openai import RateLimitError

    for attempt in range(tries):
        pacer.wait(units)
        try:
            return fn()
        except RateLimitError as e:
            msg = str(e)
            if "per day" in msg.lower() or "PerDay" in msg:
                raise RuntimeError("Daily free-tier quota used up. Re-run tomorrow: finished work is "
                                   "cached and won't be sent again.") from e
            m = re.search(r"retry in ([\d.]+)s", msg)
            wait = float(m.group(1)) + 1 if m else 30 * (attempt + 1)
            log.warning("  rate limited, waiting %.0f s (try %d/%d)", wait, attempt + 1, tries)
            time.sleep(wait)
    raise RuntimeError("still rate limited after several waits; re-run later (progress is cached)")


def embed(texts: list[str], *, model: str | None = None, batch_size: int | None = None) -> np.ndarray:
    model = model or config.EMBED_MODEL
    batch_size = batch_size or config.EMBED_BATCH
    out: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        resp = _call(_EMBED_PACER, len(batch),
                     lambda: client().embeddings.create(model=model, input=batch))
        if resp.usage:
            USAGE.add(USAGE.tokens_in, model, resp.usage.prompt_tokens)
        data = list(resp.data)
        if len(data) != len(batch):
            raise RuntimeError(f"asked for {len(batch)} embeddings, got {len(data)}")
        # Gemini's compatible endpoint can leave `index` empty; the list is then already in order
        if all(d.index is not None for d in data):
            data.sort(key=lambda d: d.index)
        out.extend(d.embedding for d in data)
    return np.asarray(out, dtype=np.float32)


def tts(text: str, path: Path, *, model: str | None = None, voice: str | None = None) -> None:
    model = model or config.TTS_MODEL
    resp = client().audio.speech.create(model=model, voice=voice or config.TTS_VOICE, input=text,
                                        response_format="mp3")
    resp.write_to_file(path)
    USAGE.add(USAGE.tts_chars, model, len(text))


def transcribe_words(path: Path, *, model: str | None = None, prompt: str | None = None) -> tuple[list[dict], float]:
    """Return ([{word, start, end}, ...], audio_seconds) using word-level timestamps."""
    model = model or config.STT_MODEL
    with open(path, "rb") as f:
        kwargs = {"prompt": prompt} if prompt else {}
        resp = client().audio.transcriptions.create(
            model=model, file=f, language="en", response_format="verbose_json",
            timestamp_granularities=["word"], **kwargs,
        )
    words = [{"word": w.word, "start": float(w.start), "end": float(w.end)} for w in (resp.words or [])]
    duration = float(getattr(resp, "duration", 0) or (words[-1]["end"] if words else 0))
    USAGE.add(USAGE.stt_seconds, model, duration)
    return words, duration
