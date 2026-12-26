"""F1: build the RU distillation corpus (Wikipedia + LLM summaries + synthetic).

One combined corpus per language (F1-D3): Wikipedia sentences from the
developer's cyclic_rlhf queries, sentences from the meno-lite-0.2 summaries
and the agreement template pairs (F1-D7 source hygiene: no deterministic
synthetic tails). Cross-source duplicates are dropped (the first source in
the build order wins: wikipedia > llm_summaries > synthetic).

Usage:
    python scripts/f1_build_ru.py [--cap-wiki 160000] [--cap-llm 60000] [--seed 42]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Iterator
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scorers"))

from train.corpora import filter_sentences, split_into_sentences  # noqa: E402
from train.synthetic import (  # noqa: E402
    agreement_breaks,
    agreement_controls,
)

WIKI_PATH = Path.home() / "datasets" / "cyclic_rlhf" / "summary.jsonl"
LLM_PATH = Path.home() / "datasets" / "cyclic_rlhf" / "summary_with_responses_part.jsonl"
OUTPUT_DIR = Path("data/f1-corpora/ru")

WIKI_PROVENANCE = {"source": "cyclic_rlhf/summary.jsonl (query после '\\n\\n' — статья Википедии)"}
LLM_PROVENANCE = {
    "source": "cyclic_rlhf/summary_with_responses_part.jsonl",
    "generator": "bond005/meno-lite-0.2 (commit d2ae961, October pipeline)",
}


def stream_sentences(path: Path, field: str, article_part: bool) -> Iterator[str]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError:
                continue
            value = record.get(field)
            if not isinstance(value, str) or not value.strip():
                continue
            if article_part:
                _, separator, rest = value.partition("\n\n")
                if separator:
                    value = rest
            yield from split_into_sentences(value)


def collect(
    path: Path,
    field: str,
    article_part: bool,
    cap: int,
) -> list[str]:
    """Собрать кап предложений."""
    kept: list[str] = []
    seen: set[str] = set()
    for sentence in stream_sentences(path, field, article_part):
        filtered = filter_sentences([sentence], "ru")
        if not filtered or filtered[0] in seen:
            continue
        seen.add(filtered[0])
        kept.append(filtered[0])
        if len(kept) >= cap:
            break
    return kept


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cap-wiki", type=int, default=160_000)
    parser.add_argument("--cap-llm", type=int, default=60_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print("streaming Wikipedia articles...", flush=True)
    wiki = collect(WIKI_PATH, "query", article_part=True, cap=args.cap_wiki)
    print(f"wiki: {len(wiki)} sentences", flush=True)
    print("streaming LLM summaries...", flush=True)
    llm = collect(LLM_PATH, "response", article_part=False, cap=args.cap_llm)
    print(f"llm: {len(llm)} sentences", flush=True)

    records: list[dict[str, object]] = []
    seen: set[str] = set()

    def extend(texts: list[str], source: str, provenance: object) -> None:
        dropped = 0
        for text in texts:
            if text in seen:
                dropped += 1
                continue
            seen.add(text)
            records.append({"text": text, "source": source, "provenance": provenance})
        if dropped:
            print(f"  dropped {dropped} cross-source duplicates from {source}", flush=True)

    extend(wiki, "wikipedia", WIKI_PROVENANCE)
    extend(llm, "llm_summaries", LLM_PROVENANCE)
    extend(agreement_breaks("ru"), "synthetic", {"kind": "agreement_breaks"})
    extend(agreement_controls("ru"), "synthetic", {"kind": "agreement_controls"})
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    lines = "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n"
    path = OUTPUT_DIR / "ru.jsonl"
    path.write_text(lines, encoding="utf-8")
    digest = hashlib.sha256(lines.encode("utf-8")).hexdigest()
    counts: dict[str, int] = {}
    for record in records:
        source = str(record["source"])
        counts[source] = counts.get(source, 0) + 1
    print(f"ru.jsonl: {len(records)} sentences, sha256={digest[:16]}…, counts={counts}", flush=True)
    # Симметрично EN-сборщику: pyarrow/torch могут уронить финализацию.
    import os

    os._exit(0)
    return 0  # unreachable


if __name__ == "__main__":
    sys.exit(main())
