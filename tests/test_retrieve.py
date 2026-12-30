import numpy as np
import pytest

from shorts import config
from shorts.retrieve import BM25, Retriever, mmr, rrf, tokenize


def test_tokenize_stems_plurals_and_drops_stopwords():
    assert tokenize("The Empires of the Mauryas") == ["empire", "maurya"]
    assert tokenize("Ashoka’s dynasties") == ["ashoka", "dynasty"]


def test_bm25_finds_keyword_match(corpus_chunks):
    bm = BM25([c.text for c in corpus_chunks])
    top = bm.search("Bastille prison Paris", 3)
    assert top[0][0] == 4
    assert bm.search("the of and", 3) == []  # all stopwords -> nothing


def test_rrf_rewards_agreement():
    fused = rrf([[1, 2, 3], [2, 1, 4], [2, 5]])
    assert fused[0][0] == 2  # ranked high by all three lists
    assert {d for d, _ in fused} == {1, 2, 3, 4, 5}


def test_rrf_formula():
    fused = dict(rrf([[7], [9, 7]], k=60))
    assert fused[7] == pytest.approx(1 / 61 + 1 / 62)
    assert fused[9] == pytest.approx(1 / 61)


def test_mmr_prefers_diversity():
    # docs 0 and 1 are near-duplicates; 2 is different but a bit less relevant
    vecs = np.array([[1, 0], [0.99, 0.141], [0, 1]], dtype=np.float32)
    sim = lambda i, j: float(vecs[i] @ vecs[j])  # noqa: E731
    rel = {0: 1.0, 1: 0.95, 2: 0.8}
    assert mmr([0, 1, 2], rel, sim, k=2, lam=0.5) == [0, 2]
    assert mmr([0, 1, 2], rel, sim, k=2, lam=1.0) == [0, 1]  # lambda=1 is plain relevance


def test_mmr_returns_k_unique():
    sim = lambda i, j: 0.0  # noqa: E731
    out = mmr(list(range(10)), {i: 1 - i / 10 for i in range(10)}, sim, k=4)
    assert out == [0, 1, 2, 3]


@pytest.mark.parametrize("mode", ["bm25", "vector", "hybrid"])
def test_retriever_modes_find_the_right_passage(retriever, mode):
    res = retriever.search("Why did Ashoka give up war after Kalinga?", k=3, mode=mode, use_mmr=False)
    assert res.hits[0].chunk.id in {"test-book:0", "test-book:1"}
    assert len({h.chunk.id for h in res.hits}) == len(res.hits)


def test_hybrid_mmr_drops_near_duplicate(retriever):
    plain = retriever.search("Ashoka Asoka Kalinga war", k=2, mode="hybrid", use_mmr=False)
    assert {h.chunk.id for h in plain.hits} == {"test-book:0", "test-book:1"}
    diverse = retriever.search("Ashoka Asoka Kalinga war", k=2, mode="hybrid", use_mmr=True)
    assert diverse.hits[0].chunk.id in {"test-book:0", "test-book:1"}
    assert len(diverse.hits) == 2


def test_weak_flag_uses_best_cosine(retriever, monkeypatch):
    monkeypatch.setattr(config, "MIN_SIMILARITY", 0.35)
    good = retriever.search("Hannibal Alps elephants", mode="hybrid")
    bad = retriever.search("smartphone touchscreen battery", mode="hybrid")
    assert not good.weak
    assert bad.weak


def test_vector_mode_needs_embeddings(corpus_chunks):
    r = Retriever(corpus_chunks)  # BM25-only index
    assert r.search("Magna Carta", mode="bm25").hits[0].chunk.id == "test-book:7"
    with pytest.raises(RuntimeError):
        r.search("Magna Carta", mode="hybrid")
    # MMR still works without vectors (falls back to word overlap)
    assert len(r.search("king war prison", mode="bm25", k=3).hits) <= 3


def test_extra_queries_are_fused(retriever):
    res = retriever.search("Paris 1789", extra_queries=["Bastille stormed"], mode="hybrid")
    assert res.queries == ["Paris 1789", "Bastille stormed"]
    assert res.hits[0].chunk.id == "test-book:4"
