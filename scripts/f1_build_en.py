"""F1: build the EN distillation corpora (Wikipedia stream + synthetic tails).

Streams the pinned `20231101.en` revision of wikimedia/wikipedia with the
datasets streaming API, extracts sentences with the E4/F1 rules, caps the
pool, and writes per-model corpora. Without an EN LLM-summary source yet
(F1-D2), the grammar configuration gets large synthetic negative tails
(word salads and giant concatenations score ungrammatical for the teacher),
so the positive share can land in the 20–80% window; the actual share is
verified at labeling time.

Usage:
    python scripts/f1_build_en.py [--cap-wiki 160000] [--seed 42]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections.abc import Iterator
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scorers"))

from train.corpora import filter_sentences, split_into_sentences  # noqa: E402
from train.synthetic import (  # noqa: E402
    agreement_breaks,
    agreement_controls,
    clean_shorts,
    giant_sentences,
    word_salads,
)

WIKIPEDIA_REVISION = "20231101.en"
OUTPUT_DIR = Path("data/f1-corpora/en")

WIKI_PROVENANCE = {
    "source": "wikimedia/wikipedia",
    "revision": WIKIPEDIA_REVISION,
}


def stream_wikipedia(cap: int) -> list[str]:
    from datasets import load_dataset  # type: ignore[import-not-found]

    stream: Iterator[dict] = load_dataset(  # type: ignore[assignment]
        "wikimedia/wikipedia", WIKIPEDIA_REVISION, split="train", streaming=True
    )
    kept: list[str] = []
    seen: set[str] = set()
    for article in stream:
        text = article.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        for sentence in split_into_sentences(text):
            filtered = filter_sentences([sentence], "en")
            if not filtered or filtered[0] in seen:
                continue
            seen.add(filtered[0])
            kept.append(filtered[0])
            if len(kept) >= cap:
                return kept
    return kept


def write_corpus(model: str, records: list[dict[str, object]]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    lines = "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n"
    path = OUTPUT_DIR / f"{model}.jsonl"
    path.write_text(lines, encoding="utf-8")
    digest = hashlib.sha256(lines.encode("utf-8")).hexdigest()
    counts: dict[str, int] = {}
    for record in records:
        source = str(record["source"])
        counts[source] = counts.get(source, 0) + 1
    print(f"{model}: {len(records)} sentences, sha256={digest[:16]}…, counts={counts}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cap-wiki", type=int, default=160_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"streaming {WIKIPEDIA_REVISION}...", flush=True)
    wiki = stream_wikipedia(args.cap_wiki)
    print(f"wiki: {len(wiki)} sentences", flush=True)
    rng = random.Random(args.seed)

    grammar = (
        [{"text": text, "source": "wikipedia", "provenance": WIKI_PROVENANCE} for text in wiki]
        + [
            {"text": text, "source": "synthetic", "provenance": {"kind": "agreement_breaks"}}
            for text in agreement_breaks("en")
        ]
        + [
            {"text": text, "source": "synthetic", "provenance": {"kind": "agreement_controls"}}
            for text in agreement_controls("en")
        ]
        + [
            {"text": text, "source": "synthetic", "provenance": {"kind": "word_salads"}}
            for text in word_salads(wiki[:60_000], rng, count=40_000)
        ]
        + [
            {"text": text, "source": "synthetic", "provenance": {"kind": "giant_sentences"}}
            for text in giant_sentences(wiki[:40_000], rng, count=10_000)
        ]
    )
    write_corpus("grammar_en", grammar)

    readability = (
        [{"text": text, "source": "wikipedia", "provenance": WIKI_PROVENANCE} for text in wiki]
        + [
            {"text": text, "source": "synthetic", "provenance": {"kind": "word_salads"}}
            for text in word_salads(wiki[:30_000], rng, count=15_000)
        ]
        + [
            {"text": text, "source": "synthetic", "provenance": {"kind": "giant_sentences"}}
            for text in giant_sentences(wiki[:30_000], rng, count=5_000)
        ]
        + [
            {"text": text, "source": "synthetic", "provenance": {"kind": "clean_shorts"}}
            for text in clean_shorts(wiki, rng, count=10_000)
        ]
    )
    write_corpus("readability_en", readability)
    return 0


if __name__ == "__main__":
    sys.exit(main())
