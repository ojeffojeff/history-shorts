"""Shared fixtures. Nothing here needs an API key or network: embeddings are faked."""

from __future__ import annotations

import hashlib
import os

import numpy as np
import pytest

# An empty value (not a missing one) also stops python-dotenv from loading a real key from .env,
# so no test can make a paid call by accident.
os.environ["OPENAI_API_KEY"] = ""
os.environ["GEMINI_API_KEY"] = ""
os.environ["SHORTS_PROVIDER"] = "openai"

from shorts.chunking import Chunk  # noqa: E402
from shorts.retrieve import Retriever, tokenize  # noqa: E402


def fake_embed(texts: list[str], dim: int = 256) -> np.ndarray:
    """Deterministic bag-of-words hashing 'embedding': texts sharing words get similar vectors."""
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in tokenize(t):
            h = int(hashlib.md5(w.encode()).hexdigest(), 16)
            out[i, h % dim] += 1.0 if (h >> 8) % 2 else -1.0
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.maximum(norms, 1e-9)


def make_chunk(i: int, text: str, book: str = "test-book", chapter: str = "1", title: str = "Chapter One",
               pages: tuple[int, int] | None = None) -> Chunk:
    return Chunk(id=f"{book}:{i}", book=book, chapter=chapter, chapter_title=title, text=text,
                 tokens=len(text.split()), page_start=pages[0] if pages else None,
                 page_end=pages[1] if pages else None)


CORPUS = [
    "Ashoka invaded Kalinga and was horrified by the violence, so he gave up war and followed dhamma.",
    "Asoka the Mauryan king renounced war after Kalinga and adopted the peaceful doctrines of Buddhism.",
    "Mohenjodaro had a Great Bath lined with bricks and made watertight with natural tar.",
    "Hannibal marched his army from Spain over the Alps into Italy with elephants.",
    "The people of Paris stormed the Bastille prison on the fourteenth of July 1789.",
    "The Phoenicians invented a short alphabet of twenty-two letters for trade.",
    "Gutenberg in Mainz invented printing with movable letters of lead.",
    "King John signed the Magna Carta at Runnymede in 1215.",
]


@pytest.fixture
def corpus_chunks() -> list[Chunk]:
    return [make_chunk(i, t) for i, t in enumerate(CORPUS)]


@pytest.fixture
def retriever(corpus_chunks) -> Retriever:
    emb = fake_embed([c.text for c in corpus_chunks])
    return Retriever(corpus_chunks, emb, embed_query=fake_embed)
