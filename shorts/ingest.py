"""Extract + clean the source books, chunk them, embed the chunks, and save a local index.

    python -m shorts.ingest              # full build (embeddings need GEMINI_API_KEY (free) or OPENAI_API_KEY; cached by hash)
    python -m shorts.ingest --no-embed   # chunks only (BM25 works, vector search doesn't)
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections import Counter
from pathlib import Path

from . import config
from .chunking import Block, Chunk, chunk_blocks

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# generic cleaning
# ---------------------------------------------------------------------------

_JUNK_CHARS = dict.fromkeys(map(ord, "￼­﻿"), None)


def normalize_text(text: str) -> str:
    text = text.translate(_JUNK_CHARS).replace("\r\n", "\n").replace("\r", "\n")
    return text.replace(" ", " ")


def fix_hyphenation(text: str) -> str:
    """'civil-\\nisation' -> 'civilisation'. Keeps real hyphens ('well-known') on one line alone."""
    return re.sub(r"(\w)-[ \t]*\n[ \t]*([a-z])", r"\1\2", text)


def unwrap(text: str) -> str:
    """Join hard-wrapped lines inside a paragraph and collapse whitespace."""
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------------------
# PDF (NCERT)
# ---------------------------------------------------------------------------

_PDF_NOISE = [
    re.compile(r"\.indd\b", re.I),             # print-shop slug: "Chapter 7-8.indd 62 22 April 2022 02:36"
    re.compile(r"^rationalised \d{4}-\d{2}$", re.I),
    re.compile(r"^our pasts\s*[–-]\s*i$", re.I),  # running book title
    re.compile(r"^\d{1,3}$"),                   # page numbers
]


def _line_key(line: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\d+", "", line)).strip().lower()


def find_repeated_lines(pages: list[list[str]], min_pages: int = 3, max_words: int = 8) -> set[str]:
    """Short lines that show up on many pages of one file are running headers/footers."""
    counts: Counter[str] = Counter()
    for lines in pages:
        counts.update({_line_key(l) for l in lines if 0 < len(l.split()) <= max_words})
    return {k for k, c in counts.items() if c >= min_pages and k}


def printed_page_number(lines: list[str]) -> int | None:
    for l in lines[:3] + lines[-3:]:
        if re.fullmatch(r"\d{1,3}", l.strip()):
            return int(l.strip())
    for l in lines:
        m = re.search(r"\.indd\s+(\d{1,3})\b", l)
        if m:
            return int(m.group(1))
    return None


def is_heading(line: str) -> bool:
    words = line.split()
    return (0 < len(words) <= 8 and not re.search(r"[.,;:!?”\"]$", line)
            and line[:1].isupper() and not line.isupper())


def pdf_page_paragraphs(raw_lines: list[str], drop: set[str]) -> list[tuple[str, bool]]:
    """Turn one page of pypdf lines into (paragraph, is_heading) pairs.

    pypdf keeps a trailing space on lines that wrap inside a paragraph and none at the end of a
    paragraph or a heading. We use that as the paragraph signal.
    """
    paras: list[tuple[str, bool]] = []
    buf: list[str] = []

    def end_para():
        if buf:
            text = fix_hyphenation("\n".join(buf))
            paras.append((unwrap(text), False))
            buf.clear()

    for raw in raw_lines:
        line = raw.strip()
        if not line or any(p.search(line) for p in _PDF_NOISE) or _line_key(line) in drop:
            continue
        if line.startswith("CHAPTER ") or (line.isupper() and len(line.split()) <= 8):
            end_para()  # chapter banner; the title lives in sources.json
            continue
        continues = raw.endswith(" ") and not raw.endswith("  ") or line.endswith("-")
        if not buf and not continues and is_heading(line):
            paras.append((line, True))
            continue
        buf.append(line)
        if not continues:
            end_para()
    end_para()
    return paras


def pdf_blocks(path: Path, book: dict, chapter: str, chapter_title: str) -> list[Block]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = [normalize_text(p.extract_text() or "").split("\n") for p in reader.pages]
    drop = find_repeated_lines([[l.strip() for l in p] for p in pages])
    blocks: list[Block] = []
    section: str | None = None
    for i, lines in enumerate(pages):
        page_no = printed_page_number([l.strip() for l in lines if l.strip()])
        for text, heading in pdf_page_paragraphs(lines, drop):
            if heading:
                section = text
                continue
            if len(text.split()) < 4:  # stray labels, map captions
                continue
            blocks.append(Block(text=text, book=book["id"], chapter=chapter, chapter_title=chapter_title,
                                page=page_no if page_no is not None else i + 1, section=section))
    return blocks


# ---------------------------------------------------------------------------
# Project Gutenberg plain text
# ---------------------------------------------------------------------------

def strip_gutenberg_boilerplate(text: str) -> str:
    text = normalize_text(text)
    start = re.search(r"^\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*$", text, re.M | re.I)
    end = re.search(r"^\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG EBOOK.*$", text, re.M | re.I)
    if start:
        text = text[start.end():]
        end = re.search(r"^\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG EBOOK.*$", text, re.M | re.I)
    if end:
        text = text[:end.start()]
    return text.strip()


def _is_caps(p: str) -> bool:
    letters = [c for c in p if c.isalpha()]
    return bool(letters) and not any(c.islower() for c in letters)


def _is_caption(p: str) -> bool:
    """Illustration captions and photo credits that Gutenberg keeps inline."""
    return (
        _is_caps(p)
        or bool(re.fullmatch(r"_[^\n]*_", p))                      # _Photo: G. W. Ritchey_
        or bool(re.fullmatch(r"\([^)]*\)", p) and len(p) < 160)   # (Nebula photographed 1910)
        or p.startswith("[Illustration")
    )


_ROMAN_HEADING = re.compile(r"^([IVXLC]+)\.?\s*\n(.+)$", re.S)
_SMALL_WORDS = {"a", "an", "and", "as", "at", "by", "for", "in", "of", "on", "or", "the", "to", "with"}


def smart_title(s: str) -> str:
    words = s.strip().rstrip(".").lower().split()
    return " ".join(w if (i and w in _SMALL_WORDS) else w[:1].upper() + w[1:] for i, w in enumerate(words))


def _is_caption_line(line: str) -> bool:
    s = line.strip()
    long_words = re.findall(r"[A-Za-z]{3,}", s)
    return (
        (len(long_words) >= 2 and _is_caps(s))                 # LANDSCAPE BEFORE LIFE
        or bool(re.fullmatch(r"_[^_]*_", s))                    # _Photo: John J. Ward_
        or bool(re.fullmatch(r"\([A-Z][^)]*\)", s) and len(s) < 80)  # (SLIGHTLY MAGNIFIED)
    )


def gutenberg_blocks(path: Path, book: dict) -> list[Block]:
    text = fix_hyphenation(strip_gutenberg_boilerplate(path.read_text(encoding="utf-8")))
    text = re.sub(r"(\w)- (?=[a-z])", r"\1-", text)  # transcription slips like "sabre- toothed"
    s = re.search(book["body_start"], text, re.M)
    e = re.search(book["body_end"], text, re.M)
    if not s or not e:
        raise ValueError(f"{book['id']}: body markers not found")
    body = text[s.start():e.start()]
    paras = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]

    blocks: list[Block] = []
    chapter, title, pending_caps = "0", "", []
    n_chapters = 0
    for p in paras:
        if book["heading_style"] == "roman":
            m = _ROMAN_HEADING.match(p)
            if m and _is_caps(m.group(2)):
                chapter, title = m.group(1), smart_title(unwrap(m.group(2)))
                continue
            if _is_caption(p):
                continue
            # captions sometimes sit inside a paragraph with no blank line around them
            p = "\n".join(l for l in p.split("\n") if not _is_caption_line(l))
            if not p.strip():
                continue
        else:  # "caps": one or more ALL-CAPS paragraphs in a row introduce a chapter
            if _is_caps(p):
                pending_caps.append(unwrap(p))
                continue
            if pending_caps:
                n_chapters += 1
                chapter, title = str(n_chapters), smart_title(pending_caps[-1])
                pending_caps = []
            if _is_caption(p):
                continue
        para = unwrap(p)
        if len(para.split()) < 4:
            continue
        blocks.append(Block(text=para, book=book["id"], chapter=chapter, chapter_title=title,
                            section=title))
    return blocks


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------

def load_sources() -> list[dict]:
    return json.loads(config.SOURCES_FILE.read_text())["books"]


def book_blocks(book: dict) -> list[Block]:
    folder = config.BOOKS_DIR / book["dir"]
    if book["type"] == "pdf":
        blocks: list[Block] = []
        for f in book["files"]:
            path = folder / f["file"]
            if not path.exists():
                log.warning("missing %s (see README for where to get it) - skipping", path)
                continue
            blocks += pdf_blocks(path, book, f["chapter"], f["title"])
        return blocks
    path = folder / book["file"]
    if not path.exists():
        log.warning("missing %s - skipping", path)
        return []
    return gutenberg_blocks(path, book)


def build_chunks() -> list[Chunk]:
    chunks: list[Chunk] = []
    for book in load_sources():
        blocks = book_blocks(book)
        book_chunks = chunk_blocks(blocks)
        # ids must be unique across books
        for i, c in enumerate(book_chunks):
            c.id = f"{c.book}:{i}"
        log.info("%s: %d paragraphs -> %d chunks", book["id"], len(blocks), len(book_chunks))
        chunks += book_chunks
    return chunks


def main(argv: list[str] | None = None) -> None:
    from . import index, llm

    ap = argparse.ArgumentParser(description="Build the retrieval index from data/books/")
    ap.add_argument("--no-embed", action="store_true", help="skip embeddings (BM25-only index)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    chunks = build_chunks()
    if not chunks:
        raise SystemExit("No source text found under data/books/. See README > Data.")
    embeddings = None
    if not args.no_embed:
        embeddings = index.embed_chunks(chunks)
    index.save(chunks, embeddings)

    toks = [c.tokens for c in chunks]
    by_book = Counter(c.book for c in chunks)
    print(f"\n{len(chunks)} chunks ({', '.join(f'{b}: {n}' for b, n in by_book.items())})")
    print(f"tokens per chunk (est.): min {min(toks)}, median {sorted(toks)[len(toks)//2]}, max {max(toks)}; "
          f"total {sum(toks):,}")
    print(f"saved to {config.INDEX_DIR}")
    print(f"API usage: {llm.USAGE.summary()}")


if __name__ == "__main__":
    main()
