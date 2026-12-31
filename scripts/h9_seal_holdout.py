#!/usr/bin/env python3
"""H9-D1: seal the holdout before any layer freezing.

RU: продолжение правила E7-D1 (первые 50 потоковых строк Gazeta с ≥ 2000
cl100k-токенов заморожены как выборка); holdout = следующие 20 таких строк.
EN: 20 строк Multi-News, не пересекающиеся с выборкой (seed 42).

Манифест с ID, позициями и SHA-256 коммитится в Git; тексты лежат локально
вне Git. Разметка контрольной выборки начинается только после фиксации слоя.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import urllib.request
from pathlib import Path
from typing import Any

MIN_RU_TOKENS = 2000
RU_HOLDOUT = 20
EN_HOLDOUT = 20
ROWS_URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=IlyaGusev/gazeta&config=default&split=train"
)


def gazeta_rows(offset: int, length: int) -> list[dict[str, Any]]:
    url = f"{ROWS_URL}&offset={offset}&length={length}"
    with urllib.request.urlopen(url, timeout=60) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return [item["row"] for item in payload["rows"]]


def fetch_ru_holdout(
    cache_file: Path, selection_text_hashes: set[str]
) -> list[dict[str, str]]:
    """RU-holdout: строки Gazeta ПОЗЖЕ всех строк выборки (позиция > 1997 —
    максимум индекса замороженного образца), с ≥ 2000 cl100k-токенов, без
    дубликатов текста внутри holdout и с выборкой; первые 20 по порядку.

    Правило самодостаточно и записано в манифесте: точный потоковый фильтр
    E7-D1 не воспроизводится из образца (плотность отбора не совпадает),
    поэтому holdout не зависит от него, а выборка остаётся нетронутой.
    """
    import tiktoken

    encoder = tiktoken.get_encoding("cl100k_base")
    rows: list[dict[str, Any]] = []
    if cache_file.exists():
        rows = json.loads(cache_file.read_text(encoding="utf-8"))
    else:
        offset = 0
        while True:
            chunk = gazeta_rows(offset, 100)
            if not chunk:
                break
            rows.extend(chunk)
            offset += len(chunk)
            if offset >= 2600:  # выборка заканчивается позицией 1997
                break
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")

    max_selection_position = 1997  # максимальный index замороженного образца
    seen_hashes: set[str] = set(selection_text_hashes)
    chosen: list[dict[str, str]] = []
    for position, row in enumerate(rows):
        if position <= max_selection_position:
            continue
        if len(encoder.encode(row["text"])) < MIN_RU_TOKENS:
            continue
        text_hash = hashlib.sha256(row["text"].encode("utf-8")).hexdigest()
        if text_hash in seen_hashes:
            continue
        seen_hashes.add(text_hash)
        chosen.append(
            {
                "doc_id": f"gazeta-h{position}",
                "document": row["text"],
                "reference": row["summary"],
                "lang": "ru",
                "source": (
                    f"IlyaGusev/gazeta (MIT), row position {position}, "
                    f"beyond the selection sample (max index 1997)"
                ),
            }
        )
        if len(chosen) >= RU_HOLDOUT:
            break
    if len(chosen) < RU_HOLDOUT:
        raise ValueError(f"only {len(chosen)} holdout rows found; extend the scan")
    return chosen


def fetch_en_holdout(
    src_path: Path, tgt_path: Path, selection_lines: set[int]
) -> list[dict[str, str]]:
    src = src_path.read_text(encoding="utf-8").splitlines()
    tgt = tgt_path.read_text(encoding="utf-8").splitlines()
    import tiktoken

    encoder = tiktoken.get_encoding("cl100k_base")
    eligible = [
        index
        for index in range(len(src))
        if index not in selection_lines
        and len(encoder.encode(src[index])) >= 1500
    ]
    rng = random.Random(42)
    chosen = sorted(rng.sample(eligible, EN_HOLDOUT))
    return [
        {
            "doc_id": f"multinews-h{index}",
            "document": src[index].replace("NEWLINE_CHAR", "\n").strip(),
            "reference": tgt[index].strip(),
            "lang": "en",
            "source": f"alexfabbri/multi_news (research use only), line {index}",
        }
        for index in chosen
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--en-src", default="/tmp/opencode/h9/mn/test.src.cleaned")
    parser.add_argument("--en-tgt", default="/tmp/opencode/h9/mn/test.tgt")
    parser.add_argument("--selection-meta", default="data/h9-selection/pairs.meta.json")
    parser.add_argument("--gazeta", default="data/gazeta_sample.jsonl")
    parser.add_argument("--output-dir", default="data/h9-holdout")
    parser.add_argument("--gazeta-cache", default="data/h9-holdout/gazeta-rows.json")
    args = parser.parse_args()

    selection_meta = json.loads(
        Path(args.selection_meta).read_text(encoding="utf-8")
    )
    selection_lines = {
        int(record["line"]) for record in selection_meta["en"]["lines"]
    }
    selection_text_hashes: set[str] = set()
    for line in Path(args.gazeta).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        selection_text_hashes.add(
            hashlib.sha256(row["text"].encode("utf-8")).hexdigest()
        )
    ru_docs = fetch_ru_holdout(Path(args.gazeta_cache), selection_text_hashes)
    en_docs = fetch_en_holdout(
        Path(args.en_src), Path(args.en_tgt), selection_lines
    )
    documents = ru_docs + en_docs

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict[str, str]] = []
    with (output_dir / "holdout.jsonl").open("w", encoding="utf-8") as handle:
        for doc in documents:
            handle.write(json.dumps(doc, ensure_ascii=False) + "\n")
            manifest_rows.append(
                {
                    "doc_id": doc["doc_id"],
                    "lang": doc["lang"],
                    "source": doc["source"],
                    "doc_sha256": hashlib.sha256(
                        doc["document"].encode("utf-8")
                    ).hexdigest(),
                    "ref_sha256": hashlib.sha256(
                        doc["reference"].encode("utf-8")
                    ).hexdigest(),
                }
            )
    manifest = {
        "sealed": "2026-12-31",
        "rule": (
            "holdout stays unlabelled until the layer choice is frozen "
            "(H9-D1/D4); texts live outside Git"
        ),
        "documents": manifest_rows,
        "count": len(manifest_rows),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(f"sealed {len(manifest_rows)} holdout documents in {output_dir}")


if __name__ == "__main__":
    main()
