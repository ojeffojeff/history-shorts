"""Writes the script from numbered passages. Every fact needs a [n] citation; the citations get
checked here too (not just trusted) and turned into the sources list for the video.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass, field
from functools import lru_cache

from . import config
from .chunking import Chunk
from .retrieve import Hit

log = logging.getLogger(__name__)

_CITE = re.compile(r"\s*\[(\d+(?:\s*,\s*\d+)*)\]")


@lru_cache(maxsize=1)
def _books() -> dict[str, dict]:
    data = json.loads(config.SOURCES_FILE.read_text())
    return {b["id"]: b for b in data["books"]}


def book_info(book_id: str) -> dict:
    return _books().get(book_id, {"id": book_id, "short": book_id, "title": book_id, "author": "", "year": ""})


def format_pages(chunk: Chunk) -> str:
    if chunk.page_start is None:
        return ""
    if chunk.page_end is None or chunk.page_end == chunk.page_start:
        return f"p. {chunk.page_start}"
    return f"pp. {chunk.page_start}–{chunk.page_end}"


def format_citation(chunk: Chunk, books: dict[str, dict] | None = None) -> str:
    """Human-readable source line, e.g.
    'H. G. Wells, A Short History of the World (1922), ch. XXIX "King Asoka"'
    'NCERT, Our Pasts – I, ch. 7 "From a Kingdom to an Empire", pp. 62–63'
    """
    b = (books or {}).get(chunk.book) or book_info(chunk.book)
    year = b.get("year", "")
    head = b.get("short", b.get("title", chunk.book))
    if year and year[:4].isdigit() and b.get("type") == "gutenberg":
        head += f" ({year[:4]})"
    parts = [head, f'ch. {chunk.chapter} "{chunk.chapter_title}"']
    pages = format_pages(chunk)
    if pages:
        parts.append(pages)
    return ", ".join(parts)


def numbered_passages(hits: list[Hit]) -> str:
    return "\n\n".join(f"[{n}] Source: {format_citation(h.chunk)}\n{h.chunk.text}" for n, h in enumerate(hits, 1))


# ---------------------------------------------------------------------------
# script data
# ---------------------------------------------------------------------------

@dataclass
class Sentence:
    text: str
    citations: list[int] = field(default_factory=list)


@dataclass
class Script:
    topic: str
    sentences: list[Sentence]
    grounded: bool = True          # False = written from general knowledge, flagged as such
    dropped: list[str] = field(default_factory=list)  # factual sentences removed for lacking a citation

    @property
    def narration(self) -> str:
        return " ".join(strip_citations(s.text) for s in self.sentences)

    @property
    def cited_text(self) -> str:
        return " ".join(f"{strip_citations(s.text)} {''.join(f'[{c}]' for c in s.citations)}".strip()
                        for s in self.sentences)

    def to_dict(self) -> dict:
        return {"topic": self.topic, "grounded": self.grounded, "dropped": self.dropped,
                "sentences": [asdict(s) for s in self.sentences]}

    @classmethod
    def from_dict(cls, d: dict) -> "Script":
        return cls(d["topic"], [Sentence(**s) for s in d["sentences"]], d.get("grounded", True),
                   d.get("dropped", []))


def strip_citations(text: str) -> str:
    return re.sub(r"\s+([.,!?;:])", r"\1", _CITE.sub("", text)).strip()


def extract_citations(text: str) -> list[int]:
    nums: list[int] = []
    for m in _CITE.finditer(text):
        nums += [int(x) for x in m.group(1).split(",")]
    return nums


def word_count(text: str) -> int:
    return len(text.split())


def parse_script(data: dict, topic: str, n_passages: int, *, grounded: bool = True,
                 max_words: int = config.SCRIPT_MAX_WORDS) -> Script:
    """Validate the model's JSON. Citations outside 1..n are dropped; in grounded mode a factual
    sentence (not a question) that ends up with no valid citation is removed and recorded."""
    raw = data.get("sentences") or []
    sentences: list[Sentence] = []
    dropped: list[str] = []
    for item in raw:
        if isinstance(item, str):
            text, cites = item, extract_citations(item)
        else:
            text = str(item.get("text", ""))
            cites = list(item.get("citations") or []) + extract_citations(text)
        clean = strip_citations(text)
        if not clean:
            continue
        valid = sorted({int(c) for c in cites if str(c).isdigit() and 1 <= int(c) <= n_passages})
        if grounded and not valid and not clean.endswith("?"):
            dropped.append(clean)
            continue
        sentences.append(Sentence(clean, valid))

    # keep it speakable in under a minute: trim whole sentences from the end
    while len(sentences) > 1 and word_count(" ".join(s.text for s in sentences)) > max_words:
        sentences.pop()
    if dropped:
        log.warning("dropped %d uncited sentence(s): %s", len(dropped), dropped)
    return Script(topic, sentences, grounded, dropped)


SYSTEM = """You write narration for 60-second vertical history videos.
Rules:
- Use ONLY facts stated in the numbered passages. Do not add names, dates, numbers or events that the passages do not contain.
- End every factual sentence with its citation(s), like [2] or [1][3]. A rhetorical question needs no citation.
- If the passages disagree, say so briefly or pick the claim both support.
- Open with a short hook (a question or a surprising fact from the passages). End with a quiet takeaway the passages support.
- Plain, simple English. 100 to 130 words in total. No headings, no emojis, no stage directions.
Reply as JSON: {"sentences": [{"text": "...", "citations": [1, 2]}, ...]}"""

SYSTEM_GENERAL = """You write narration for 60-second vertical history videos.
The source library does not cover this topic, so you are writing from general knowledge.
Stick to widely accepted facts; avoid precise numbers you are unsure of.
Open with a hook, plain English, 100 to 130 words, no headings or emojis.
Reply as JSON: {"sentences": [{"text": "...", "citations": []}, ...]}"""


def build_prompt(topic: str, hits: list[Hit]) -> tuple[str, str]:
    return SYSTEM, f"Topic: {topic}\n\nPassages:\n\n{numbered_passages(hits)}"


def generate_script(topic: str, hits: list[Hit], *, grounded: bool = True, chat_json=None) -> Script:
    from . import llm

    chat_json = chat_json or llm.chat_json
    if grounded:
        system, user = build_prompt(topic, hits)
        data = chat_json(system, user, temperature=0.4)
        return parse_script(data, topic, len(hits), grounded=True)
    data = chat_json(SYSTEM_GENERAL, f"Topic: {topic}", temperature=0.6)
    return parse_script(data, topic, 0, grounded=False)


# ---------------------------------------------------------------------------
# sources + description
# ---------------------------------------------------------------------------

def sources_list(script: Script, hits: list[Hit]) -> list[dict]:
    """One entry per passage the script actually cites (in citation-number order)."""
    used: dict[int, list[int]] = {}
    for si, s in enumerate(script.sentences):
        for c in s.citations:
            used.setdefault(c, []).append(si)
    out = []
    for n in sorted(used):
        ch = hits[n - 1].chunk
        b = book_info(ch.book)
        out.append({
            "n": n,
            "book": b.get("title", ch.book),
            "author": b.get("author", ""),
            "chapter": ch.chapter,
            "chapter_title": ch.chapter_title,
            "pages": format_pages(ch) or None,
            "chunk_id": ch.id,
            "citation": format_citation(ch),
            "sentences": used[n],
            "url": b.get("url"),
        })
    return out


def title_and_description(script: Script) -> dict:
    from . import llm

    data = llm.chat_json(
        "You write YouTube Shorts metadata for history videos. Reply as JSON: "
        '{"title": "...", "description": "..."}. Title under 70 characters, no clickbait lies. '
        "Description: 1-2 plain sentences.",
        script.narration,
        temperature=0.5,
    )
    return {"title": str(data.get("title", script.topic)).strip(),
            "description": str(data.get("description", "")).strip()}


def description_text(meta: dict, script: Script, sources: list[dict], image_credits: list[dict],
                     music_credit: str | None, voice_label: str = "text-to-speech") -> str:
    lines = [meta["title"], "", meta["description"], ""]
    if script.grounded:
        lines.append("Sources (passages the narration cites):")
        lines += [f"[{s['n']}] {s['citation']}" for s in sources]
    else:
        lines.append("NOTE: The source library does not cover this topic. This narration was written "
                     "from the model's general knowledge and is NOT backed by cited sources.")
    lines += ["", "Images (Wikimedia Commons):"]
    lines += [f"- {c['title']} by {c['artist'] or 'unknown'}, {c['license']} ({c['page_url']})" for c in image_credits]
    if music_credit:
        lines += ["", f"Music: {music_credit}"]
    lines += ["", f"Narration voice is computer-generated ({voice_label}).", "", "#history #shorts"]
    return "\n".join(lines) + "\n"
