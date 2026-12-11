"""The index on disk: chunks.jsonl + embeddings.npy (same row order) + a sqlite cache of
embeddings keyed by sha256(model + text), so re-running ingest or eval only embeds new text.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
from pathlib import Path
from typing import Callable

import numpy as np

from . import config
from .chunking import Chunk

log = logging.getLogger(__name__)

EmbedFn = Callable[[list[str]], np.ndarray]


def content_key(model: str, text: str) -> str:
    return hashlib.sha256(f"{model}\n{text}".encode()).hexdigest()


class EmbeddingCache:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS emb (key TEXT PRIMARY KEY, dim INTEGER, vec BLOB)")

    def get_many(self, keys: list[str]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for i in range(0, len(keys), 500):
            part = keys[i:i + 500]
            q = f"SELECT key, vec FROM emb WHERE key IN ({','.join('?' * len(part))})"
            for k, blob in self.db.execute(q, part):
                out[k] = np.frombuffer(blob, dtype=np.float32)
        return out

    def put_many(self, items: dict[str, np.ndarray]) -> None:
        self.db.executemany(
            "INSERT OR REPLACE INTO emb VALUES (?, ?, ?)",
            [(k, int(v.shape[0]), np.asarray(v, dtype=np.float32).tobytes()) for k, v in items.items()],
        )
        self.db.commit()


def normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.maximum(norms, 1e-12)


def embed_texts(texts: list[str], *, embed_fn: EmbedFn | None = None, model: str | None = None,
                cache: EmbeddingCache | None = None) -> np.ndarray:
    """Embed with cache. Only texts not already cached are sent to the API."""
    from . import llm

    model = model or config.EMBED_MODEL
    embed_fn = embed_fn or (lambda batch: llm.embed(batch, model=model))
    cache = cache or EmbeddingCache(config.INDEX_DIR / "embed_cache.sqlite")
    keys = [content_key(model, t) for t in texts]
    found = cache.get_many(list(dict.fromkeys(keys)))
    missing = [k for k in dict.fromkeys(keys) if k not in found]
    if missing:
        first_text = {k: t for k, t in zip(keys, texts)}
        # save after every batch, so a rate-limit crash halfway through loses nothing on re-run
        step = config.EMBED_BATCH
        for i in range(0, len(missing), step):
            part = missing[i:i + step]
            new = embed_fn([first_text[k] for k in part])
            fresh = dict(zip(part, new))
            cache.put_many(fresh)
            found.update(fresh)
            if len(missing) > step:
                log.info("  embedded %d / %d", min(i + step, len(missing)), len(missing))
    return normalize(np.stack([found[k] for k in keys]).astype(np.float32))


def embed_chunks(chunks: list[Chunk], **kw) -> np.ndarray:
    return embed_texts([c.text for c in chunks], **kw)


def save(chunks: list[Chunk], embeddings: np.ndarray | None, folder: Path | None = None) -> None:
    folder = folder or config.INDEX_DIR
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "chunks.jsonl", "w") as f:
        for c in chunks:
            f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
    emb_path = folder / "embeddings.npy"
    if embeddings is not None:
        np.save(emb_path, embeddings)
    elif emb_path.exists():
        emb_path.unlink()  # stale vectors would no longer line up with the chunks
    (folder / "manifest.json").write_text(json.dumps({
        "chunks": len(chunks),
        "embedding_model": config.EMBED_MODEL if embeddings is not None else None,
        "dim": int(embeddings.shape[1]) if embeddings is not None else None,
    }, indent=2))


def load(folder: Path | None = None) -> tuple[list[Chunk], np.ndarray | None]:
    folder = folder or config.INDEX_DIR
    path = folder / "chunks.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"No index at {folder}. Run: python -m shorts.ingest")
    chunks = [Chunk.from_dict(json.loads(l)) for l in path.read_text().splitlines() if l.strip()]
    emb_path = folder / "embeddings.npy"
    emb = np.load(emb_path) if emb_path.exists() else None
    if emb is not None and len(emb) != len(chunks):
        raise ValueError("embeddings.npy doesn't match chunks.jsonl; re-run python -m shorts.ingest")
    manifest = folder / "manifest.json"
    built_with = json.loads(manifest.read_text()).get("embedding_model") if manifest.exists() else None
    if emb is not None and built_with and built_with != config.EMBED_MODEL:
        # query vectors from another model would live in a different space: refuse instead of
        # returning nonsense rankings
        raise ValueError(f"index was embedded with {built_with} but SHORTS_EMBED_MODEL is "
                         f"{config.EMBED_MODEL}; re-run python -m shorts.ingest")
    return chunks, emb
