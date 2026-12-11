"""Karaoke subtitles: match the script's words to the timed words (difflib, so "thirteen" vs
"13" doesn't throw off everything after it like the old version did), clean up the timings, then
draw 3-word lines with PIL with the current word highlighted.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import config


@dataclass
class Word:
    text: str
    start: float
    end: float


def norm(token: str) -> str:
    return re.sub(r"[^\w]", "", token.lower().replace("’", "'"))


def align_words(script_tokens: list[str], asr_words: list[dict], total: float | None = None) -> list[Word]:
    """Give every script token a (start, end) using the ASR words it matches.

    Tokens with no ASR match get time interpolated between the neighbouring matched tokens,
    split by character length.
    """
    if not script_tokens:
        return []
    total = total if total is not None else (asr_words[-1]["end"] if asr_words else 0.0)
    a = [norm(t) for t in script_tokens]
    b = [norm(w["word"]) for w in asr_words]
    times: list[tuple[float, float] | None] = [None] * len(a)
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                w = asr_words[j1 + k]
                times[i1 + k] = (float(w["start"]), float(w["end"]))
        elif tag == "replace" and j2 > j1:
            # same stretch of speech, different spelling: spread the ASR span over the script tokens
            span_start, span_end = float(asr_words[j1]["start"]), float(asr_words[j2 - 1]["end"])
            _spread(script_tokens, times, i1, i2, span_start, span_end)

    # fill remaining gaps between known neighbours
    i = 0
    while i < len(times):
        if times[i] is not None:
            i += 1
            continue
        j = i
        while j < len(times) and times[j] is None:
            j += 1
        left = times[i - 1][1] if i > 0 else 0.0
        right = times[j][0] if j < len(times) else max(total, left)
        if right <= left:
            right = left + 0.25 * (j - i)
        _spread(script_tokens, times, i, j, left, right)
        i = j
    return smooth([Word(t, s, e) for t, (s, e) in zip(script_tokens, times)])


def _spread(tokens, times, i1, i2, start, end):
    lengths = [max(len(norm(t)), 1) for t in tokens[i1:i2]]
    total = sum(lengths)
    t = start
    for k, n in enumerate(lengths):
        d = (end - start) * n / total
        times[i1 + k] = (t, t + d)
        t += d


def smooth(words: list[Word], min_dur: float = 0.06) -> list[Word]:
    """Make timings monotonic and contiguous: each word lasts until the next one starts."""
    out: list[Word] = []
    for w in words:
        start = max(w.start, out[-1].start + min_dur) if out else max(w.start, 0.0)
        out.append(Word(w.text, start, max(w.end, start + min_dur)))
    for i in range(len(out) - 1):
        out[i].end = out[i + 1].start
    return [Word(w.text, round(w.start, 3), round(w.end, 3)) for w in out]


def to_srt(words: list[Word]) -> str:
    def tc(s: float) -> str:
        ms = int(round(s * 1000))
        h, ms = divmod(ms, 3_600_000)
        m, ms = divmod(ms, 60_000)
        sec, ms = divmod(ms, 1000)
        return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}"

    return "".join(f"{i}\n{tc(w.start)} --> {tc(w.end)}\n{w.text}\n\n" for i, w in enumerate(words, 1))


# ---------------------------------------------------------------------------
# karaoke events
# ---------------------------------------------------------------------------

@dataclass
class Event:
    words: list[str]
    active: int
    start: float
    end: float
    hook: bool = False
    first_in_line: bool = False


def group_lines(words: list[Word], size: int = 3) -> list[list[Word]]:
    """First word alone (the hook), then lines of up to `size` words that never cross a sentence end."""
    if not words:
        return []
    lines = [[words[0]]]
    current: list[Word] = []
    for w in words[1:]:
        current.append(w)
        if len(current) == size or re.search(r"[.!?]['\"”’]?$", w.text):
            lines.append(current)
            current = []
    if current:
        lines.append(current)
    return lines


def karaoke_events(words: list[Word], size: int = 3) -> list[Event]:
    events: list[Event] = []
    for li, line in enumerate(group_lines(words, size)):
        texts = [w.text for w in line]
        for k, w in enumerate(line):
            events.append(Event(texts, k, w.start, w.end, hook=(li == 0), first_in_line=(k == 0)))
    return events


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------

FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Verdana Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
]


@lru_cache(maxsize=8)
def load_font(size: int):
    import os

    from PIL import ImageFont

    for path in [os.getenv("SHORTS_FONT"), *FONT_CANDIDATES]:
        if path and Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


TEXT_COLORS = ((255, 255, 255), (217, 217, 217))   # top -> bottom gradient
ACTIVE_COLORS = ((255, 196, 0), (242, 108, 7))
HOOK_COLORS = ((222, 0, 41), (120, 0, 200))
BOX_COLOR = (30, 30, 30, 200)


def _gradient(size: tuple[int, int], top, bottom) -> "Image.Image":
    from PIL import Image

    w, h = size
    t = np.linspace(0, 1, h)[:, None]
    rows = (1 - t) * np.array(top) + t * np.array(bottom)
    arr = np.repeat(rows[:, None, :], w, axis=1).astype(np.uint8)
    return Image.fromarray(arr)


def render_event(event: Event, font_size: int = 76, max_width: int = 960) -> np.ndarray:
    """RGBA image: rounded dark box, words in a soft white gradient, active word in orange."""
    from PIL import Image, ImageDraw

    size = int(font_size * 1.35) if event.hook else font_size
    font = load_font(size)
    words = event.words
    space = font.getlength(" ")
    widths = [font.getlength(w) for w in words]
    while sum(widths) + space * (len(words) - 1) > max_width and size > 30:
        size -= 4
        font = load_font(size)
        space = font.getlength(" ")
        widths = [font.getlength(w) for w in words]
    ascent, descent = font.getmetrics()
    text_w = int(sum(widths) + space * (len(words) - 1))
    text_h = ascent + descent
    pad_x, pad_y = 30, 16
    W, H = text_w + 2 * pad_x, text_h + 2 * pad_y

    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(img).rounded_rectangle([0, 0, W - 1, H - 1], radius=24, fill=BOX_COLOR)
    x = pad_x
    for i, (word, w) in enumerate(zip(words, widths)):
        colors = HOOK_COLORS if event.hook else (ACTIVE_COLORS if i == event.active else TEXT_COLORS)
        mask = Image.new("L", (W, H), 0)
        ImageDraw.Draw(mask).text((x, pad_y), word, font=font, fill=255)
        img.paste(_gradient((W, H), *colors), (0, 0), mask)
        x += w + space
    return np.array(img)


def swell(t: float, duration: float = 0.1) -> float:
    """Pop-in scale for a new line: grows from ~0 to full size over `duration` seconds."""
    return min(1.0, t / duration + 0.02)


def subtitle_clips(events: list[Event], video_size=config.VIDEO_SIZE, y_center: float = 0.75):
    from moviepy import ImageClip

    W, H = video_size
    clips = []
    for ev in events:
        if ev.end <= ev.start:
            continue
        arr = render_event(ev)
        h, w = arr.shape[:2]
        clip = ImageClip(arr).with_start(ev.start).with_duration(ev.end - ev.start)
        if ev.first_in_line:
            clip = clip.resized(lambda t: swell(t))
            pos = lambda t, w=w, h=h: (W / 2 - w * swell(t) / 2, H * y_center - h * swell(t) / 2)  # noqa: E731
        else:
            pos = (W / 2 - w / 2, H * y_center - h / 2)
        clips.append(clip.with_position(pos))
    return clips
