"""Topic -> 60 s video. Every stage writes its output to cache/<slug>/ and is skipped on rerun."""

from __future__ import annotations

import json
import logging
import re
import shutil
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, TypeVar

from . import config

log = logging.getLogger(__name__)
T = TypeVar("T")


def slugify(topic: str, max_len: int = 60) -> str:
    s = unicodedata.normalize("NFKD", topic).encode("ascii", "ignore").decode()
    s = re.sub(r"[^a-zA-Z0-9]+", "-", s).strip("-").lower()
    return s[:max_len].rstrip("-") or "untitled"


class WeakRetrieval(RuntimeError):
    pass


@dataclass
class Stage:
    dir: Path

    def json(self, name: str, make: Callable[[], T]) -> T:
        path = self.dir / name
        if path.exists():
            log.info("  cached: %s", name)
            return json.loads(path.read_text())
        value = make()
        path.write_text(json.dumps(value, indent=2, ensure_ascii=False))
        return value

    def file(self, name: str, make: Callable[[Path], object]) -> Path:
        path = self.dir / name
        if path.exists():
            log.info("  cached: %s", name)
            return path
        make(path)
        return path


def make_video(topic: str, *, allow_general: bool = False, rewrite: bool = True, fresh: bool = False,
               music_enabled: bool = True) -> dict:
    from . import assemble, llm, music, script, subtitles, visuals, voice
    from .retrieve import load_retriever, rewrite_query

    slug = slugify(topic)
    cache_dir = config.CACHE_DIR / slug
    if fresh and cache_dir.exists():
        shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    st = Stage(cache_dir)
    log.info("topic: %s  (cache: %s)", topic, cache_dir)

    # 1. retrieve ------------------------------------------------------------
    def do_retrieve():
        retriever = load_retriever(allow_no_vectors=False)
        extra = [rewrite_query(topic)] if rewrite else []
        res = retriever.search(topic, extra_queries=extra)
        return {
            "queries": res.queries, "best_cosine": res.best_cosine, "weak": res.weak,
            "threshold": config.MIN_SIMILARITY,
            "hits": [{"chunk": h.chunk.to_dict(), "score": h.score, "cosine": h.cosine, "bm25": h.bm25}
                     for h in res.hits],
        }

    log.info("[1/7] retrieving passages")
    retrieval = st.json("retrieval.json", do_retrieve)
    from .chunking import Chunk
    from .retrieve import Hit
    hits = [Hit(Chunk.from_dict(h["chunk"]), h["score"], h["cosine"], h["bm25"]) for h in retrieval["hits"]]
    grounded = not retrieval["weak"]
    if not grounded:
        msg = (f"Weak retrieval for {topic!r}: best passage similarity {retrieval['best_cosine']:.2f} "
               f"< {retrieval['threshold']:.2f}. The library (NCERT Our Pasts I, Wells 1922, van Loon 1921) "
               f"doesn't really cover this.")
        if not allow_general:
            raise WeakRetrieval(msg + " Re-run with --allow-general to write it from general knowledge "
                                      "(it will be flagged as unsourced).")
        log.warning(msg + " Continuing from general knowledge (flagged).")

    # 2. script ----------------------------------------------------------------
    log.info("[2/7] writing script (%s)", "grounded, cited" if grounded else "GENERAL KNOWLEDGE")
    scr = script.Script.from_dict(st.json(
        "script.json", lambda: script.generate_script(topic, hits, grounded=grounded).to_dict()))
    if not scr.sentences:
        raise RuntimeError("Script came back empty (every sentence lacked a citation). Try another topic.")
    sources = script.sources_list(scr, hits) if grounded else []
    (cache_dir / "narration.txt").write_text(scr.narration + "\n")
    (cache_dir / "script_cited.txt").write_text(scr.cited_text + "\n")

    # 3. voice -----------------------------------------------------------------
    log.info("[3/7] voice-over")
    audio = st.file(voice.audio_name(), lambda p: voice.synthesize(scr.narration, p))

    # 4. word timestamps + subtitles ------------------------------------------
    log.info("[4/7] word timestamps")
    asr = st.json("asr_words.json", lambda: dict(zip(("words", "duration"),
                                                      voice.word_timestamps(audio, scr.narration))))
    words = subtitles.align_words(scr.narration.split(), asr["words"], asr["duration"])
    (cache_dir / "subtitles.srt").write_text(subtitles.to_srt(words))
    events = subtitles.karaoke_events(words)

    # 5. images ----------------------------------------------------------------
    log.info("[5/7] images from Wikimedia Commons")
    queries = st.json("image_queries.json", lambda: visuals.image_queries(scr.narration))
    credits = st.json("images.json", lambda: visuals.fetch_images(queries, cache_dir / "images"))
    if not credits:
        (cache_dir / "images.json").unlink(missing_ok=True)  # don't cache a failed fetch
        raise RuntimeError("No freely licensed images found. Delete cache/<slug>/image_queries.json to retry.")
    images = [cache_dir / "images" / c["file"] for c in credits]

    # 6. music -----------------------------------------------------------------
    log.info("[6/7] music mood")
    mood = st.json("mood.json", lambda: {"mood": music.classify_mood(scr.narration)})["mood"]
    track = music.pick_track(mood, slug) if music_enabled else None
    if music_enabled and not track:
        log.warning("no tracks in %s/%s - rendering without music", config.MUSIC_DIR, mood)

    # 7. render ----------------------------------------------------------------
    meta = st.json("meta.json", lambda: script.title_and_description(scr))
    out = config.OUTPUT_DIR / f"{slug}.mp4"
    log.info("[7/7] rendering %s", out)
    assemble.render(images=images, voice=audio, events=events, out=out, music=track, seed=slug)

    music_credit = f"{track.stem} ({mood}), royalty-free track from Pixabay" if track else None
    (config.OUTPUT_DIR / f"{slug}.description.txt").write_text(
        script.description_text(meta, scr, sources, credits, music_credit, voice.label()))
    (config.OUTPUT_DIR / f"{slug}.sources.json").write_text(json.dumps({
        "topic": topic, "grounded": grounded, "best_cosine": retrieval["best_cosine"],
        "script": scr.to_dict(), "sources": sources, "images": credits, "music": music_credit,
    }, indent=2, ensure_ascii=False))
    log.info("done: %s", out)
    log.info("API usage this run: %s", llm.USAGE.summary())
    return {"video": out, "grounded": grounded, "sources": sources}
