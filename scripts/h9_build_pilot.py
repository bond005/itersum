#!/usr/bin/env python3
"""H9-D1: build the pilot triples (document D, candidate C, reference R).

RU documents come from ``data/gazeta_sample.jsonl`` (IlyaGusev/gazeta,
MIT-licensed; the sample was frozen by E7-D1). EN documents come from
CNN/DailyMail 3.0.0 (research use only — texts are never redistributed).
Candidates are deterministic perturbations and extractive baselines of varied
quality, all reproducible from a fixed seed; no model-generated text enters
the pilot, so no judge can leak into the candidates (H9-D1).

Output: ``data/h9-pilot/pairs.jsonl`` — one row per candidate with source
hashes, builder identity and the document hash. Lengths are computed in a
separate step (H9-D1 item 3) because the GTE tokenizer is a model dependency.

Русские инструкции сборщиков и английские — парой; комментарии двуязычные.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from itersum.evaluation.h9_pairs import (
    BUILDERS,
    RANDOM_SEED,
    build_candidates,
)

# -- sources (H9-D1 item 1: sources, permissions, hashes) ---------------------


def load_ru_documents(gazeta_path: Path, indices: list[int]) -> list[dict[str, str]]:
    """RU-документы из замороженного образца Gazeta (E7-D1)."""
    by_index: dict[int, dict[str, str]] = {}
    for line in gazeta_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        by_index[int(row["index"])] = {
            "doc_id": f"gazeta-{row['index']}",
            "document": row["text"],
            "reference": row["summary"],
            "lang": "ru",
            "source": "IlyaGusev/gazeta (MIT), E7-D1 frozen sample",
        }
    missing = [index for index in indices if index not in by_index]
    if missing:
        raise ValueError(f"gazeta indices not found: {missing}")
    return [by_index[index] for index in indices]


def fetch_en_documents(
    src_url: str,
    tgt_url: str,
    indices: list[int],
    cache_dir: Path,
    range_bytes: int = 400_000,
) -> list[dict[str, str]]:
    """EN-документы Multi-News (alexfabbri/multi_news) по range-запросу.

    Лицензия «other»: исследовательское использование без перепубликации
    текстов (H9-D1). Артефакт ``NEWLINE_CHAR`` заменяется на перевод строки.
    """
    import urllib.request

    src_file = cache_dir / "multi_news_test.src.head"
    tgt_file = cache_dir / "multi_news_test.tgt.head"
    cache_dir.mkdir(parents=True, exist_ok=True)

    def fetch(url: str, target: Path, size: int) -> None:
        if target.exists():
            return
        request = urllib.request.Request(url, headers={"Range": f"bytes=0-{size - 1}"})
        with urllib.request.urlopen(request, timeout=120) as response:
            target.write_bytes(response.read())

    fetch(src_url, src_file, range_bytes)
    fetch(tgt_url, tgt_file, range_bytes)
    src_lines = src_file.read_text(encoding="utf-8").splitlines()
    tgt_lines = tgt_file.read_text(encoding="utf-8").splitlines()
    if len(src_lines) != len(tgt_lines):
        # последняя строка могла обрезаться range-запросом
        count = min(len(src_lines), len(tgt_lines))
        src_lines, tgt_lines = src_lines[:count], tgt_lines[:count]
    result: list[dict[str, str]] = []
    for index in indices:
        if index >= len(src_lines):
            raise ValueError(f"multi_news line {index} not in the fetched window")
        document = src_lines[index].replace("NEWLINE_CHAR", "\n").strip()
        reference = tgt_lines[index].strip()
        result.append(
            {
                "doc_id": f"multinews-{index}",
                "document": document,
                "reference": reference,
                "lang": "en",
                "source": "alexfabbri/multi_news (research use only)",
            }
        )
    return result


# -- manifest ----------------------------------------------------------------


def write_pairs(
    pairs: list[dict[str, str]],
    output: Path,
    manifest: dict[str, Any],
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in pairs:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest_path = output.with_name(output.name.replace(".jsonl", ".meta.json"))
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="H9-D1: pilot triple builder")
    parser.add_argument("--gazeta", default="data/gazeta_sample.jsonl")
    parser.add_argument("--output", default="data/h9-pilot/pairs.jsonl")
    parser.add_argument(
        "--ru-indices", default="19,21,27,33", help="Gazeta sample indices"
    )
    parser.add_argument(
        "--en-src",
        default=(
            "https://huggingface.co/datasets/alexfabbri/multi_news/resolve/"
            "main/data/test.src.cleaned"
        ),
    )
    parser.add_argument(
        "--en-tgt",
        default=(
            "https://huggingface.co/datasets/alexfabbri/multi_news/resolve/"
            "main/data/test.tgt"
        ),
    )
    parser.add_argument("--en-indices", default="1,7,23,41")
    parser.add_argument("--en-cache", default="data/h9-pilot")
    args = parser.parse_args()

    ru_indices = [int(value) for value in args.ru_indices.split(",")]
    en_indices = [int(value) for value in args.en_indices.split(",")]
    ru_docs = load_ru_documents(Path(args.gazeta), ru_indices)
    en_docs = fetch_en_documents(
        args.en_src, args.en_tgt, en_indices, Path(args.en_cache)
    )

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

    manifest = {
        "builder": "scripts/h9_build_pilot.py",
        "seed": RANDOM_SEED,
        "ru": {
            "source": "IlyaGusev/gazeta (MIT), data/gazeta_sample.jsonl",
            "indices": ru_indices,
            "permission": "MIT; sending texts to the judge is inference, not redistribution",
        },
        "en": {
            "source": "alexfabbri/multi_news (license 'other', research use only)",
            "indices": en_indices,
            "permission": "research use only; texts are not redistributed",
            "cache_dir": args.en_cache,
        },
        "pairs": len(pairs),
        "builders": sorted(BUILDERS),
        "random_seed": RANDOM_SEED,
    }
    write_pairs(pairs, Path(args.output), manifest)
    print(f"wrote {len(pairs)} pairs to {args.output}")


if __name__ == "__main__":
    main()
