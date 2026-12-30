"""Packs paragraphs into ~500 token chunks with ~15% overlap, never across chapters.
Paragraphs that are too long get split by sentence. Tokens are estimated as words * 4/3, close
enough for English and saves installing a tokenizer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import config

_SENT_SPLIT = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"”’)]))\s+(?=[\"“‘(]?[A-Z0-9])")


def count_tokens(text: str) -> int:
    words = len(text.split())
    return (words * 4 + 2) // 3


@dataclass
class Block:
    """One paragraph of cleaned source text plus where it came from."""
    text: str
    book: str
    chapter: str
    chapter_title: str
    page: int | None = None
    section: str | None = None


@dataclass
class Chunk:
    id: str
    book: str
    chapter: str
    chapter_title: str
    text: str
    tokens: int
    page_start: int | None = None
    page_end: int | None = None
    sections: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return self.__dict__.copy()

    @classmethod
    def from_dict(cls, d: dict) -> "Chunk":
        return cls(**d)


def split_sentences(text: str) -> list[str]:
    return [s for s in _SENT_SPLIT.split(text.strip()) if s]


def _explode(block: Block, max_tokens: int) -> list[Block]:
    """Split an over-long paragraph into sentence groups that each fit in max_tokens."""
    if count_tokens(block.text) <= max_tokens:
        return [block]
    pieces: list[Block] = []
    current: list[str] = []
    for sent in split_sentences(block.text):
        # a single monster "sentence" (tables, lists) gets hard-split by words
        while count_tokens(sent) > max_tokens:
            words = sent.split()
            cut = max_tokens * 3 // 4
            head, sent = " ".join(words[:cut]), " ".join(words[cut:])
            if current:
                pieces.append(_with_text(block, " ".join(current)))
                current = []
            pieces.append(_with_text(block, head))
        if current and count_tokens(" ".join(current + [sent])) > max_tokens:
            pieces.append(_with_text(block, " ".join(current)))
            current = []
        current.append(sent)
    if current:
        pieces.append(_with_text(block, " ".join(current)))
    return pieces


def _with_text(block: Block, text: str) -> Block:
    return Block(text=text, book=block.book, chapter=block.chapter, chapter_title=block.chapter_title,
                 page=block.page, section=block.section)


def _overlap_tail(blocks: list[Block], overlap_tokens: int) -> list[Block]:
    """Last few paragraphs (or the last sentences of the last one) worth ~overlap_tokens."""
    if overlap_tokens <= 0 or not blocks:
        return []
    tail: list[Block] = []
    total = 0
    for b in reversed(blocks):
        t = count_tokens(b.text)
        if total + t <= overlap_tokens:
            tail.insert(0, b)
            total += t
            continue
        if not tail:  # last paragraph alone is too big: take its final sentences
            sents = split_sentences(b.text)
            keep: list[str] = []
            for s in reversed(sents):
                if count_tokens(" ".join([s] + keep)) > overlap_tokens:
                    break
                keep.insert(0, s)
            if keep and len(keep) < len(sents):
                tail.insert(0, _with_text(b, " ".join(keep)))
        break
    return tail


def chunk_blocks(blocks: list[Block], *, target_tokens: int = config.CHUNK_TARGET_TOKENS,
                 max_tokens: int = config.CHUNK_MAX_TOKENS,
                 overlap: float = config.CHUNK_OVERLAP) -> list[Chunk]:
    """Greedy packer. Starts a new chunk once adding the next paragraph would pass target_tokens
    (or max_tokens hard limit); the new chunk begins with ~overlap * target_tokens of the old one."""
    overlap_tokens = int(target_tokens * overlap)
    chunks: list[Chunk] = []

    # group by (book, chapter) so a chunk never spans two chapters
    groups: list[list[Block]] = []
    for b in blocks:
        if groups and (groups[-1][0].book, groups[-1][0].chapter) == (b.book, b.chapter):
            groups[-1].append(b)
        else:
            groups.append([b])

    for group in groups:
        pieces = [p for b in group for p in _explode(b, max_tokens - overlap_tokens)]
        current: list[Block] = []
        fresh = 0  # tokens in `current` that are not overlap carried from the previous chunk

        def flush():
            nonlocal current, fresh
            if fresh > 0:
                chunks.append(_make_chunk(current, len(chunks)))
                current = _overlap_tail(current, overlap_tokens)
                fresh = 0

        for p in pieces:
            size = count_tokens(" ".join(b.text for b in current + [p]))
            if current and fresh > 0 and (size > max_tokens or count_tokens(" ".join(b.text for b in current)) >= target_tokens):
                flush()
            elif current and fresh == 0 and size > max_tokens:
                current = []  # overlap would push us past the limit; drop it
            current.append(p)
            fresh += count_tokens(p.text)
        if fresh > 0:
            chunks.append(_make_chunk(current, len(chunks)))
    return chunks


def _make_chunk(blocks: list[Block], n: int) -> Chunk:
    first = blocks[0]
    pages = [b.page for b in blocks if b.page is not None]
    sections: list[str] = []
    for b in blocks:
        if b.section and b.section not in sections:
            sections.append(b.section)
    text = "\n\n".join(b.text for b in blocks)
    return Chunk(
        id=f"{first.book}:{first.chapter}:{n}",
        book=first.book,
        chapter=first.chapter,
        chapter_title=first.chapter_title,
        text=text,
        tokens=count_tokens(text),
        page_start=min(pages) if pages else None,
        page_end=max(pages) if pages else None,
        sections=sections,
    )
