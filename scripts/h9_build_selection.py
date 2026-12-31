#!/usr/bin/env python3
"""H9-D1: build the full selection triple set (RU + EN).

RU: все 50 документов замороженного образца Gazeta (E7-D1).
EN: 60 строк Multi-News тестового раздела с фиксированным детерминированным
отбором (seed 42, фильтр длины ≥ 1500 cl100k-токенов для документа).

Протокол: пилотные документы входят в выборку подбора (пилот ничего не
фиксировал; H9-D1 требует разносить только подбор/калибровку/контроль).
Выход: data/h9-selection/pairs.jsonl + pairs.meta.json (тексты — вне Git).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from itersum.evaluation.h9_pairs import RANDOM_SEED, build_candidates

MIN_EN_TOKENS = 1500


def load_ru_all(gazeta_path: Path) -> list[dict[str, str]]:
    rows = [
        json.loads(line)
        for line in gazeta_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows.sort(key=lambda row: int(row["index"]))
    return [
        {
            "doc_id": f"gazeta-{row['index']}",
            "document": row["text"],
            "reference": row["summary"],
            "lang": "ru",
            "source": "IlyaGusev/gazeta (MIT), E7-D1 frozen sample",
        }
        for row in rows
    ]


def load_en_selection(
    src_path: Path, tgt_path: Path, indices: list[int]
) -> list[dict[str, str]]:
    src = src_path.read_text(encoding="utf-8").splitlines()
    tgt = tgt_path.read_text(encoding="utf-8").splitlines()
    result: list[dict[str, str]] = []
    for index in indices:
        if index >= len(src) or index >= len(tgt):
            raise ValueError(f"multi_news line {index} beyond the file ({len(src)})")
        document = src[index].replace("NEWLINE_CHAR", "\n").strip()
        result.append(
            {
                "doc_id": f"multinews-{index}",
                "document": document,
                "reference": tgt[index].strip(),
                "lang": "en",
                "source": "alexfabbri/multi_news (research use only)",
            }
        )
    return result


def pick_en_indices(
    src_path: Path, count: int, min_tokens: int, seed: int
) -> tuple[list[int], list[dict[str, Any]]]:
    """Детерминированный отбор EN-строк: фильтр длины, затем seed-выборка."""
    import tiktoken

    encoder = tiktoken.get_encoding("cl100k_base")
    lines = src_path.read_text(encoding="utf-8").splitlines()
    eligible = [
        (index, len(encoder.encode(lines[index])))
        for index in range(len(lines))
        if len(encoder.encode(lines[index])) >= min_tokens
    ]
    rng = random.Random(seed)
    chosen = [eligible[index] for index in rng.sample(range(len(eligible)), count)]
    chosen.sort()
    records = [
        {"line": index, "doc_tokens": tokens} for index, tokens in chosen
    ]
    return [index for index, _ in chosen], records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gazeta", default="data/gazeta_sample.jsonl")
    parser.add_argument("--en-src", default="/tmp/opencode/h9/mn/test.src.cleaned")
    parser.add_argument("--en-tgt", default="/tmp/opencode/h9/mn/test.tgt")
    parser.add_argument("--en-count", type=int, default=60)
    parser.add_argument("--output", default="data/h9-selection/pairs.jsonl")
    args = parser.parse_args()

    en_indices, en_records = pick_en_indices(
        Path(args.en_src), args.en_count, MIN_EN_TOKENS, RANDOM_SEED
    )
    ru_docs = load_ru_all(Path(args.gazeta))
    en_docs = load_en_selection(Path(args.en_src), Path(args.en_tgt), en_indices)

    pairs: list[dict[str, str]] = []
    for language, docs in (("ru", ru_docs), ("en", en_docs)):
        for position, doc in enumerate(docs):
            other_reference = docs[(position + 1) % len(docs)]["reference"]
            pairs.extend(
                build_candidates(
                    doc["doc_id"],
                    doc["document"],
                    doc["reference"],
                    language,
                    other_reference=other_reference,
                )
            )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in pairs:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "builder": "scripts/h9_build_selection.py",
        "seed": RANDOM_SEED,
        "ru": {
            "source": "IlyaGusev/gazeta (MIT), data/gazeta_sample.jsonl",
            "docs": len(ru_docs),
            "permission": "MIT; judge sees texts for inference only",
        },
        "en": {
            "source": "alexfabbri/multi_news (license 'other', research use only)",
            "docs": len(en_docs),
            "min_doc_tokens": MIN_EN_TOKENS,
            "lines": en_records,
            "permission": "research use only; texts are not redistributed",
        },
        "pairs": len(pairs),
        "protocol": (
            "pilot documents join the selection set: the pilot froze no "
            "decisions (H9-D1); selection/calibration/holdout stay disjoint"
        ),
    }
    manifest_path = output.with_name("pairs.meta.json")
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(f"wrote {len(pairs)} pairs (ru {len(ru_docs)}, en {len(en_docs)}) to {output}")


if __name__ == "__main__":
    main()
