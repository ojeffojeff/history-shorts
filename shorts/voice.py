"""Voice-over + word timings for the subtitles.

SHORTS_VOICE=say (default): macOS `say`, one sentence at a time. We already know the words, so the
timings come from where the speech starts/stops in each sentence's audio, split by word length.
SHORTS_VOICE=openai: OpenAI TTS + Whisper word timestamps (paid).
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

from . import config, llm
from .chunking import split_sentences

SAMPLE_RATE = 24_000
SENTENCE_GAP = 0.18  # seconds of silence between sentences


def audio_name() -> str:
    return "voice.wav" if config.VOICE_ENGINE == "say" else "voice.mp3"


def label() -> str:
    if config.VOICE_ENGINE == "say":
        return f'macOS text-to-speech, voice "{config.SAY_VOICE}"'
    return f"OpenAI TTS ({config.TTS_MODEL})"


def synthesize(narration: str, path: Path) -> Path:
    if config.VOICE_ENGINE == "say":
        words = say_synthesize(narration, path)
        _timings_path(path).write_text(json.dumps(words, indent=1))
    else:
        llm.tts(narration, path)
    return path


def word_timestamps(path: Path, narration: str) -> tuple[list[dict], float]:
    if config.VOICE_ENGINE == "say":
        words = json.loads(_timings_path(path).read_text())
        return words, wav_duration(path)
    # passing the script as the prompt nudges Whisper towards the same spellings
    return llm.transcribe_words(path, prompt=narration[:800])


def _timings_path(path: Path) -> Path:
    return path.with_suffix(".words.json")


# --- macOS `say` -------------------------------------------------------------

def say_available() -> bool:
    return shutil.which("say") is not None


def _say_to_samples(text: str, workdir: Path, i: int) -> np.ndarray:
    txt, wav = workdir / f"s{i}.txt", workdir / f"s{i}.wav"
    txt.write_text(text)  # via a file, so text starting with "-" can't be read as a flag
    subprocess.run(["say", "-v", config.SAY_VOICE, "-r", str(config.SAY_RATE), "-f", str(txt),
                    "-o", str(wav), "--file-format=WAVE", f"--data-format=LEI16@{SAMPLE_RATE}"],
                   check=True, capture_output=True)
    return read_wav(wav)


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        assert w.getsampwidth() == 2 and w.getnchannels() == 1, "expected 16-bit mono"
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")


def write_wav(path: Path, samples: np.ndarray) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(samples.astype("<i2").tobytes())


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / w.getframerate()


def speech_span(samples: np.ndarray, rate: int = SAMPLE_RATE, threshold: float = 0.02) -> tuple[float, float]:
    """(start, end) in seconds of the part of a clip that is louder than `threshold` of full scale."""
    if not len(samples):
        return 0.0, 0.0
    loud = np.flatnonzero(np.abs(samples.astype(np.int32)) > threshold * 32768)
    if not len(loud):
        return 0.0, len(samples) / rate
    return loud[0] / rate, (loud[-1] + 1) / rate


def _weight(word: str) -> float:
    """Rough speaking time of a word: letters/digits, plus a pause after punctuation."""
    digits = len(re.sub(r"\D", "", word))  # "261" is read "two hundred sixty-one"
    w = len(re.sub(r"[^\w]", "", word)) + 2.0 + 3 * digits
    if re.search(r"[,;:—–]$", word):
        w += 4
    return w


def spread_words(words: list[str], start: float, end: float) -> list[dict]:
    """Give each word a slice of [start, end] proportional to its weight."""
    weights = [_weight(w) for w in words]
    total = sum(weights) or 1.0
    out, t = [], start
    for word, wt in zip(words, weights):
        d = (end - start) * wt / total
        out.append({"word": word, "start": round(t, 3), "end": round(t + d, 3)})
        t += d
    return out


def say_synthesize(narration: str, path: Path) -> list[dict]:
    if not say_available():
        raise RuntimeError("The free voice uses the macOS `say` command, which isn't available here. "
                           "Set SHORTS_VOICE=openai to use OpenAI TTS instead.")
    gap = np.zeros(int(SENTENCE_GAP * SAMPLE_RATE), dtype="<i2")
    pieces: list[np.ndarray] = []
    words: list[dict] = []
    offset = 0.0
    with tempfile.TemporaryDirectory() as tmp:
        for i, sentence in enumerate(split_sentences(narration)):
            samples = _say_to_samples(sentence, Path(tmp), i)
            s, e = speech_span(samples)
            words += spread_words(sentence.split(), offset + s, offset + e)
            pieces += [samples, gap]
            offset += (len(samples) + len(gap)) / SAMPLE_RATE
    write_wav(path, np.concatenate(pieces) if pieces else gap)
    return words
