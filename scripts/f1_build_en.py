"""F1: build the EN distillation corpus (Wikipedia stream + summaries + synthetic).

One combined corpus per language (F1-D3): Wikipedia sentences from the pinned
`20231101.en` revision, sentences from the LLM-generated summaries (all
`summary_responses_en_*.jsonl` files), and the synthetic agreement pairs
(F1-D7 source hygiene: minimal grammatical/broken agreement pairs, no
deterministic tails). Cross-source duplicates are dropped (the first source
in the build order wins: wikipedia > llm_summaries > synthetic). The actual
summary volume depends on which models completed (recorded in F1-D2).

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
    short_controls,
    short_pairs,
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


def summary_sentences() -> list[dict[str, str]]:
    """Предложения из всех файлов саммари (response-поле), с провенансом."""
    records: list[dict[str, str]] = []
    seen: set[str] = set()
    for path in sorted(OUTPUT_DIR.glob("summary_responses_en_*.jsonl")):
        model = path.stem.removeprefix("summary_responses_en_")
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError:
                continue
            response = record.get("response")
            if not isinstance(response, str) or not response.strip():
                continue
            for sentence in split_into_sentences(response):
                filtered = filter_sentences([sentence], "en")
                if not filtered or filtered[0] in seen:
                    continue
                seen.add(filtered[0])
                records.append(
                    {
                        "text": filtered[0],
                        "source": "llm_summaries",
                        "provenance": json.dumps({"model": model}),
                    }
                )
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cap-wiki", type=int, default=160_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"streaming {WIKIPEDIA_REVISION}...", flush=True)
    wiki = stream_wikipedia(args.cap_wiki)
    print(f"wiki: {len(wiki)} sentences", flush=True)

    summaries = summary_sentences()
    print(f"summaries: {len(summaries)} sentences", flush=True)

    rng = random.Random(args.seed)
    records: list[dict[str, object]] = []
    seen: set[str] = set()

    def extend(items: list[tuple[str, object]], source: str) -> None:
        dropped = 0
        for text, provenance in items:
            if text in seen:
                dropped += 1
                continue
            seen.add(text)
            records.append({"text": text, "source": source, "provenance": provenance})
        if dropped:
            print(f"  dropped {dropped} cross-source duplicates from {source}", flush=True)

    extend([(text, json.dumps(WIKI_PROVENANCE)) for text in wiki], "wikipedia")
    extend(
        [(record["text"], record["provenance"]) for record in summaries],
        "llm_summaries",
    )
    extend(
        [
            (text, json.dumps({"kind": "agreement_breaks"}))
            for text in agreement_breaks("en")
        ],
        "synthetic",
    )
    extend(
        [
            (text, json.dumps({"kind": "agreement_controls"}))
            for text in agreement_controls("en")
        ],
        "synthetic",
    )
    # Минимальные пары «грамматичное / ломка согласования» (F1-D7): блок
    # сбалансирован по построению, сигнал — чистая морфология согласования.
    # Грамматичных шаблонов берём втрое больше ломок, чтобы доля позитивных
    # в блоке сидела вблизи глобальной доли корпуса (ловушка F1-D7: при
    # 1:1 блок даёт ~50%, и гейт источника видит отклонение).
    pairs = short_pairs("en", rng, count=10_000)
    extras = short_controls("en", rng, count=20_000)
    extend(
        [
            (good, json.dumps({"kind": "short_pairs", "variant": "grammatical"}))
            for good, _ in pairs
        ]
        + [
            (extra, json.dumps({"kind": "short_pairs", "variant": "grammatical"}))
            for extra in extras
        ],
        "synthetic",
    )
    extend(
        [
            (broken, json.dumps({"kind": "short_pairs", "variant": "broken"}))
            for _, broken in pairs
        ],
        "synthetic",
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    lines = "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n"
    path = OUTPUT_DIR / "en.jsonl"
    path.write_text(lines, encoding="utf-8")
    digest = hashlib.sha256(lines.encode("utf-8")).hexdigest()
    counts: dict[str, int] = {}
    for record in records:
        source = str(record["source"])
        counts[source] = counts.get(source, 0) + 1
    print(f"en.jsonl: {len(records)} sentences, sha256={digest[:16]}…, counts={counts}", flush=True)
    # Известный краш финализации (PyGILState_Release) в связке
    # pyarrow/datasets + torch: выходим мимо финализации, всё уже записано.
    import os

    os._exit(0)
    return 0  # unreachable


if __name__ == "__main__":
    sys.exit(main())
