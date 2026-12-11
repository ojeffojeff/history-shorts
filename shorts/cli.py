"""python -m shorts "Ashoka and the Kalinga war" """

from __future__ import annotations

import argparse
import logging
import sys

from . import llm
from .pipeline import WeakRetrieval, make_video


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m shorts",
                                 description="Make a cited 60-second vertical history video.")
    ap.add_argument("topic", nargs="*", help="what the video is about (asked interactively if omitted)")
    ap.add_argument("--allow-general", action="store_true",
                    help="if the books don't cover the topic, write from general knowledge (flagged as unsourced)")
    ap.add_argument("--no-rewrite", action="store_true", help="skip the LLM query rewrite")
    ap.add_argument("--no-music", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="ignore cached stages for this topic")
    ap.add_argument("--list-models", action="store_true",
                    help="print the model IDs your API key can use (handy if a default model was retired)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(message)s")
    for noisy in ("httpx", "httpx2", "openai", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if args.list_models:
        try:
            print("\n".join(llm.list_models()))
        except llm.MissingKeyError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        return 0

    topic = " ".join(args.topic).strip() or input("Topic: ").strip()
    if not topic:
        ap.error("no topic given")
    try:
        result = make_video(topic, allow_general=args.allow_general, rewrite=not args.no_rewrite,
                            fresh=args.fresh, music_enabled=not args.no_music)
    except llm.MissingKeyError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except WeakRetrieval as e:
        print(f"refused: {e}", file=sys.stderr)
        return 3
    print(f"\nvideo: {result['video']}")
    for s in result["sources"]:
        print(f"  [{s['n']}] {s['citation']}")
    return 0
