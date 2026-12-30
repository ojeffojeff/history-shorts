"""Evaluation.

    python -m shorts.eval                  # retrieval recall@5: BM25 vs vector vs hybrid (+MMR)
    python -m shorts.eval --guard          # + weak-retrieval guard on in-corpus vs off-corpus topics
    python -m shorts.eval --faithfulness   # + LLM-judged faithfulness of generated scripts (uses the chat model)
    python -m shorts.eval --annotate       # (maintenance) fill chapter/page for eval/questions.jsonl

A retrieval "hit" means one of the top-k chunks contains the question's evidence sentence
(a short phrase copied from the book). This doesn't depend on how the text was chunked.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import statistics
from datetime import date
from pathlib import Path

from . import config

QUESTIONS = config.EVAL_DIR / "questions.jsonl"
TOPICS = config.EVAL_DIR / "topics.txt"
OFFTOPIC = config.EVAL_DIR / "offtopic.txt"
RESULTS = config.EVAL_DIR / "results"


def norm(s: str) -> str:
    s = s.lower().replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = s.replace("—", "-").replace("–", "-")
    return re.sub(r"\s+", " ", s).strip()


def load_questions(path: Path = QUESTIONS) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def read_lines(path: Path) -> list[str]:
    return [l.strip() for l in path.read_text().splitlines() if l.strip() and not l.startswith("#")]


# ---------------------------------------------------------------------------
# annotate gold passages
# ---------------------------------------------------------------------------

def annotate() -> None:
    from .ingest import book_blocks, load_sources

    blocks = {b["id"]: book_blocks(b) for b in load_sources()}
    qs = load_questions()
    for q in qs:
        found = [b for b in blocks[q["book"]] if norm(q["evidence"]) in norm(b.text)]
        if len(found) != 1:
            raise SystemExit(f"{q['id']}: evidence found in {len(found)} paragraphs; make it more specific")
        b = found[0]
        q.update(chapter=b.chapter, chapter_title=b.chapter_title, page=b.page)
    QUESTIONS.write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in qs))
    print(f"annotated {len(qs)} questions")


# ---------------------------------------------------------------------------
# retrieval
# ---------------------------------------------------------------------------

def is_hit(evidence: str, texts: list[str]) -> int | None:
    """1-based rank of the first text containing the evidence, else None."""
    e = norm(evidence)
    for rank, t in enumerate(texts, 1):
        if e in norm(t):
            return rank
    return None


def score_ranks(ranks: list[int | None], k: int) -> dict:
    n = len(ranks)
    return {
        f"recall@1": sum(1 for r in ranks if r == 1) / n,
        f"recall@{k}": sum(1 for r in ranks if r and r <= k) / n,
        "mrr": sum(1 / r for r in ranks if r and r <= k) / n,
        "hits": sum(1 for r in ranks if r and r <= k),
        "n": n,
    }


CONFIGS = [  # (label, mode, use_mmr)
    ("BM25 only", "bm25", False),
    ("Vector only", "vector", False),
    ("Hybrid (RRF)", "hybrid", False),
    ("Hybrid + MMR", "hybrid", True),
]


def eval_retrieval(retriever, questions: list[dict], k: int = 5) -> dict:
    out = {}
    for label, mode, use_mmr in CONFIGS:
        if mode != "bm25" and not retriever.has_vectors:
            print(f"  skipping {label}: no embeddings / API key")
            continue
        ranks, per_q = [], []
        for q in questions:
            res = retriever.search(q["question"], k=k, mode=mode, use_mmr=use_mmr)
            r = is_hit(q["evidence"], [h.chunk.text for h in res.hits])
            ranks.append(r)
            per_q.append({"id": q["id"], "rank": r, "top": [h.chunk.id for h in res.hits]})
        scores = score_ranks(ranks, k)
        by_book = {}
        for book in sorted({q["book"] for q in questions}):
            idx = [i for i, q in enumerate(questions) if q["book"] == book]
            by_book[book] = score_ranks([ranks[i] for i in idx], k)[f"recall@{k}"]
        out[label] = {**scores, "by_book": by_book, "per_question": per_q}
    return out


def eval_guard(retriever, questions: list[dict], offtopic: list[str]) -> dict:
    """Best-passage cosine for answerable questions vs topics the library can't cover."""
    def best(q: str) -> float:
        return retriever.search(q, k=1, mode="vector", use_mmr=False).best_cosine

    inside = [best(q["question"]) for q in questions]
    outside = [best(t) for t in offtopic]
    th = config.MIN_SIMILARITY
    return {
        "threshold": th,
        "in_corpus": {"n": len(inside), "passed": sum(s >= th for s in inside),
                      "min": min(inside), "median": statistics.median(inside)},
        "off_corpus": {"n": len(outside), "refused": sum(s < th for s in outside),
                       "max": max(outside), "median": statistics.median(outside),
                       "scores": dict(zip(offtopic, outside))},
    }


# ---------------------------------------------------------------------------
# faithfulness
# ---------------------------------------------------------------------------

JUDGE = """You check whether a sentence from a short history narration is supported by the cited source passages.
"supported": everything the sentence claims is stated in or directly implied by the passages.
"partial": the main claim is supported but a detail (a number, name, date, cause) is not.
"unsupported": the main claim is not in the passages, or contradicts them.
Rhetorical questions and pure scene-setting with no factual claim count as "supported".
Reply as JSON: {"verdict": "supported" | "partial" | "unsupported", "reason": "..."}"""


def judge_sentence(sentence: str, passages: list[str]) -> dict:
    from . import llm

    src = "\n\n".join(f"Passage {i}:\n{p}" for i, p in enumerate(passages, 1)) or "(no passages cited)"
    data = llm.chat_json(JUDGE, f"Sentence: {sentence}\n\n{src}", model=config.JUDGE_MODEL, temperature=0)
    v = str(data.get("verdict", "")).lower()
    return {"verdict": v if v in ("supported", "partial", "unsupported") else "unsupported",
            "reason": data.get("reason", "")}


def eval_faithfulness(retriever, topics: list[str]) -> dict:
    from .retrieve import rewrite_query
    from .script import generate_script

    rows, counts = [], {"supported": 0, "partial": 0, "unsupported": 0}
    n_sent = n_cited = n_dropped = 0
    for topic in topics:
        res = retriever.search(topic, extra_queries=[rewrite_query(topic)])
        scr = generate_script(topic, res.hits, grounded=True)
        n_dropped += len(scr.dropped)
        for s in scr.sentences:
            n_sent += 1
            n_cited += bool(s.citations)
            passages = [res.hits[c - 1].chunk.text for c in s.citations]
            v = judge_sentence(s.text, passages)
            counts[v["verdict"]] += 1
            rows.append({"topic": topic, "sentence": s.text, "citations": s.citations, **v})
        print(f"  {topic}: {len(scr.sentences)} sentences")
    return {
        "topics": len(topics), "sentences": n_sent,
        "supported": counts["supported"] / n_sent, "partial": counts["partial"] / n_sent,
        "unsupported": counts["unsupported"] / n_sent, "with_citation": n_cited / n_sent,
        "dropped_uncited": n_dropped, "judge_model": config.JUDGE_MODEL, "writer_model": config.CHAT_MODEL,
        "rows": rows,
    }


# ---------------------------------------------------------------------------

def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def main(argv: list[str] | None = None) -> None:
    from . import llm
    from .retrieve import load_retriever

    ap = argparse.ArgumentParser(prog="python -m shorts.eval")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--guard", action="store_true", help="also check the weak-retrieval threshold")
    ap.add_argument("--faithfulness", action="store_true", help="also judge generated scripts (paid)")
    ap.add_argument("--annotate", action="store_true", help="fill chapter/page in questions.jsonl")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)

    if args.annotate:
        annotate()
        return

    RESULTS.mkdir(parents=True, exist_ok=True)
    retriever = load_retriever()
    questions = load_questions()
    print(f"Retrieval: {len(questions)} questions, {len(retriever.chunks)} chunks, k={args.k}\n")
    ret = eval_retrieval(retriever, questions, args.k)
    print(f"| Retriever | recall@1 | recall@{args.k} | MRR@{args.k} |")
    print("|---|---|---|---|")
    for label, r in ret.items():
        print(f"| {label} | {pct(r['recall@1'])} | {pct(r[f'recall@{args.k}'])} ({r['hits']}/{r['n']}) | {r['mrr']:.3f} |")
    (RESULTS / "retrieval.json").write_text(json.dumps(
        {"date": str(date.today()), "k": args.k, "embedding_model": config.EMBED_MODEL, "results": ret}, indent=2))

    if args.guard:
        g = eval_guard(retriever, questions, read_lines(OFFTOPIC))
        print(f"\nWeak-retrieval guard (threshold {g['threshold']}): "
              f"{g['in_corpus']['passed']}/{g['in_corpus']['n']} answerable questions pass "
              f"(lowest {g['in_corpus']['min']:.3f}); "
              f"{g['off_corpus']['refused']}/{g['off_corpus']['n']} off-library topics refused "
              f"(highest {g['off_corpus']['max']:.3f})")
        (RESULTS / "guard.json").write_text(json.dumps(g, indent=2))

    if args.faithfulness:
        print("\nFaithfulness (LLM judge):")
        f = eval_faithfulness(retriever, read_lines(TOPICS))
        print(f"  {f['sentences']} sentences over {f['topics']} topics: supported {pct(f['supported'])}, "
              f"partial {pct(f['partial'])}, unsupported {pct(f['unsupported'])}; "
              f"{pct(f['with_citation'])} carry a citation; {f['dropped_uncited']} uncited sentences dropped")
        (RESULTS / "faithfulness.json").write_text(json.dumps(f, indent=2, ensure_ascii=False))

    print(f"\nAPI usage: {llm.USAGE.summary()}")
    print(f"results saved in {RESULTS}")


if __name__ == "__main__":
    main()
