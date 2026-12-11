"""Hybrid retrieval: BM25 + embedding cosine, merged with reciprocal rank fusion, diversified with MMR."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
from rank_bm25 import BM25Okapi

from . import config
from .chunking import Chunk

log = logging.getLogger(__name__)

STOPWORDS = frozenset("""
a about above after again against all am an and any are as at be because been before being below
between both but by can could did do does doing down during each few for from further had has have
having he her here hers him his how i if in into is it its itself just me more most my no nor not
now of off on once only or other our out over own same she should so some such than that the their
them then there these they this those through to too under until up very was we were what when
where which while who whom why will with would you your tell story history what's happened
""".split())


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens, stopwords removed, light plural stemming (empires -> empire)."""
    out = []
    for w in re.findall(r"[\w’']+", text.lower()):
        w = w.replace("’", "'").removesuffix("'s").strip("'")
        if not w or w in STOPWORDS:
            continue
        if len(w) > 4 and w.endswith("ies"):
            w = w[:-3] + "y"
        elif len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
            w = w[:-1]
        out.append(w)
    return out


# ---------------------------------------------------------------------------
# rankers
# ---------------------------------------------------------------------------

class BM25:
    def __init__(self, texts: Sequence[str]):
        self.bm25 = BM25Okapi([tokenize(t) or ["_empty_"] for t in texts])

    def search(self, query: str, n: int) -> list[tuple[int, float]]:
        q = tokenize(query)
        if not q:
            return []
        scores = self.bm25.get_scores(q)
        order = np.argsort(-scores)[:n]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]


def cosine_search(embeddings: np.ndarray, query_vec: np.ndarray, n: int) -> list[tuple[int, float]]:
    sims = embeddings @ query_vec
    order = np.argsort(-sims)[:n]
    return [(int(i), float(sims[i])) for i in order]


def rrf(rankings: Sequence[Sequence[int]], k: int = config.RRF_K) -> list[tuple[int, float]]:
    """Reciprocal rank fusion: score(d) = sum over lists of 1 / (k + rank), rank starting at 1."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


def mmr(candidates: Sequence[int], relevance: dict[int, float], similarity: Callable[[int, int], float],
        k: int, lam: float = config.MMR_LAMBDA) -> list[int]:
    """Maximal marginal relevance: greedily pick lam * relevance - (1 - lam) * max similarity to picks.

    `relevance` should be on a 0..1 scale (we divide fused scores by the best one).
    """
    selected: list[int] = []
    pool = list(candidates)
    while pool and len(selected) < k:
        best, best_score = None, -np.inf
        for c in pool:
            redundancy = max((similarity(c, s) for s in selected), default=0.0)
            score = lam * relevance.get(c, 0.0) - (1 - lam) * redundancy
            if score > best_score:
                best, best_score = c, score
        selected.append(best)
        pool.remove(best)
    return selected


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


# ---------------------------------------------------------------------------
# retriever
# ---------------------------------------------------------------------------

@dataclass
class Hit:
    chunk: Chunk
    score: float                 # fused (or single-ranker) score used for ordering
    cosine: float | None = None  # query-chunk cosine similarity, when embeddings exist
    bm25: float | None = None


@dataclass
class Result:
    query: str
    hits: list[Hit]
    mode: str
    best_cosine: float | None = None
    queries: list[str] = field(default_factory=list)

    @property
    def weak(self) -> bool:
        """True when even the best passage is only loosely related to the query."""
        return self.best_cosine is not None and self.best_cosine < config.MIN_SIMILARITY


class Retriever:
    MODES = ("bm25", "vector", "hybrid")

    def __init__(self, chunks: list[Chunk], embeddings: np.ndarray | None = None,
                 embed_query: Callable[[list[str]], np.ndarray] | None = None):
        self.chunks = chunks
        self.embeddings = embeddings
        self.embed_query = embed_query
        self.bm25 = BM25([f"{c.chapter_title}. {c.text}" for c in chunks])
        self._tokens: dict[int, set[str]] = {}

    @property
    def has_vectors(self) -> bool:
        return self.embeddings is not None and self.embed_query is not None

    def _similarity(self, i: int, j: int) -> float:
        if self.embeddings is not None:
            return float(self.embeddings[i] @ self.embeddings[j])
        for x in (i, j):
            if x not in self._tokens:
                self._tokens[x] = set(tokenize(self.chunks[x].text))
        return jaccard(self._tokens[i], self._tokens[j])

    def search(self, query: str, *, k: int = config.TOP_K, mode: str = "hybrid", use_mmr: bool = True,
               extra_queries: Sequence[str] = (), n_candidates: int = config.CANDIDATES) -> Result:
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}")
        if mode in ("vector", "hybrid") and not self.has_vectors:
            raise RuntimeError("No embeddings in the index (or no API key for the query). "
                               "Run `python -m shorts.ingest` with GEMINI_API_KEY (or OPENAI_API_KEY) set, or use mode='bm25'.")
        queries = [query, *[q for q in extra_queries if q and q != query]]

        rankings: list[list[int]] = []
        bm25_scores: dict[int, float] = {}
        cosines: dict[int, float] = {}
        best_cos = None

        if mode in ("bm25", "hybrid"):
            for q in queries:
                res = self.bm25.search(q, n_candidates)
                rankings.append([i for i, _ in res])
                for i, s in res:
                    bm25_scores[i] = max(s, bm25_scores.get(i, 0.0))
        if mode in ("vector", "hybrid"):
            qvecs = self.embed_query(queries)
            all_sims = self.embeddings @ qvecs.T          # (n_chunks, n_queries)
            best_per_chunk = all_sims.max(axis=1)
            best_cos = float(best_per_chunk.max())
            for qi in range(len(queries)):
                res = cosine_search(self.embeddings, qvecs[qi], n_candidates)
                rankings.append([i for i, _ in res])
            cosines = {i: float(best_per_chunk[i]) for r in rankings for i in r}

        fused = rrf(rankings) if len(rankings) > 1 else [(i, 1.0 / (config.RRF_K + r)) for r, i in
                                                          enumerate(rankings[0] if rankings else [], 1)]
        fused = fused[:n_candidates]
        if not fused:
            return Result(query, [], mode, best_cos, queries)
        top = fused[0][1]
        relevance = {i: s / top for i, s in fused}

        if use_mmr:
            order = mmr([i for i, _ in fused], relevance, self._similarity, k)
        else:
            order = [i for i, _ in fused[:k]]
        hits = [Hit(self.chunks[i], relevance[i], cosines.get(i), bm25_scores.get(i)) for i in order]
        return Result(query, hits, mode, best_cos, queries)


def rewrite_query(topic: str) -> str:
    """Ask the LLM for a keyword-rich search query (names, places, dates) for the topic."""
    from . import llm

    data = llm.chat_json(
        "You turn a short video topic into a search query for a library of history books. "
        'Reply as JSON: {"query": "..."}. Use 8-20 words: key people, places, events, dates, '
        "and older spellings the books might use (e.g. Asoka for Ashoka). No commentary.",
        f"Topic: {topic}",
        temperature=0,
    )
    return str(data.get("query", "")).strip()


def load_retriever(*, allow_no_vectors: bool = True) -> Retriever:
    from . import index, llm

    chunks, emb = index.load()
    embed_query = None
    if emb is not None and llm.has_key():
        embed_query = lambda qs: index.embed_texts(list(qs))  # noqa: E731  (cached by content hash)
    elif not allow_no_vectors:
        raise RuntimeError("Vector search needs embeddings and an API key (GEMINI_API_KEY or OPENAI_API_KEY).")
    return Retriever(chunks, emb, embed_query)
