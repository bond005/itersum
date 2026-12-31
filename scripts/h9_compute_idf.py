#!/usr/bin/env python3
"""H9-D6: рассчитать idf-таблицы для GTE BERTScore.

- ``ref-idf`` — по эталонам выборки (официальная семантика BERTScore):
  ``idf(t) = −log((1 + df(t)) / (1 + M))`` (df по документам, сглаживание +1).
- ``wiki-idf`` — по Википедиям: ``wikimedia/wikipedia`` ``20231101.ru`` /
  ``20231101.en`` (CC BY-SA/GFDL; поставляются только частоты), резервуарная
  выборка ``target`` статей (seed 42), токенизация GTE, ``idf(t) =
  log(N / (1 + df(t)))``.

Выход: JSON ``{id_токена: вес}`` + метаданные (корпус, ревизия, seed, число
статей и токенов, формула, sha256). Запускать ДО вскрытия контрольной —
таблицы входят в кэш-идентичность метрики (H9-D6).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

from itersum.evaluation.gte import load_gte_encoder

WIKI_REVISION = "20231101"
RESERVOIR_SEED = 42


def ref_idf(pairs_file: Path, encoder: Any, token_limit: int = 0) -> dict[str, Any]:
    """idf по эталонам выборки (только MIT-чистые строки — gazeta/rupara/enpara)."""
    rows = [
        json.loads(line)
        for line in pairs_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    public_prefixes = ("gazeta-", "gazeta-h", "rupara", "enpara")
    references = [
        row["reference"]
        for row in rows
        if row["cand_id"] == "r" and row["doc_id"].startswith(public_prefixes)
    ]
    document_freq: dict[int, int] = {}
    tokenizer = encoder.tokenizer
    documents = 0
    total_tokens = 0
    for reference in references:
        ids = list(tokenizer.encode(reference, add_special_tokens=False))
        if token_limit and len(ids) > token_limit:
            ids = ids[:token_limit]
        documents += 1
        total_tokens += len(ids)
        for token_id in set(ids):
            document_freq[token_id] = document_freq.get(token_id, 0) + 1
    table = {
        str(token_id): -math.log((1 + freq) / (1 + documents))
        for token_id, freq in document_freq.items()
    }
    return {
        "mode": "ref-idf",
        "corpus": f"selection references ({pairs_file}), {documents} docs",
        "documents": documents,
        "tokens": total_tokens,
        "formula": "idf(t) = -log((1 + df(t)) / (1 + M))",
        "table": table,
    }


def wiki_idf(
    config: str, target: int, encoder: Any, token_limit: int = 500
) -> dict[str, Any]:
    """idf по Википедии: резервуарная выборка статей, df по документам."""
    from datasets import load_dataset  # type: ignore[import-untyped]

    stream = load_dataset(
        "wikimedia/wikipedia", config, split="train", streaming=True
    )
    rng = random.Random(RESERVOIR_SEED)
    reservoir: list[str] = []
    seen = 0
    max_scan = target * 20
    for row in stream:
        text = str(row.get("text") or "")
        if len(text) < 300:
            continue
        seen += 1
        if len(reservoir) < target:
            reservoir.append(text)
        else:
            position = rng.randint(0, seen - 1)
            if position < target:
                reservoir[position] = text
        if seen >= max_scan:
            break
    tokenizer = encoder.tokenizer
    document_freq: dict[int, int] = {}
    total_tokens = 0
    for text in reservoir:
        # токенизировать только начало (экономно; предупреждение о длине
        # model_max_length не срабатывает)
        ids = list(
            tokenizer.encode(text[:2500], add_special_tokens=False)
        )
        if token_limit and len(ids) > token_limit:
            ids = ids[:token_limit]
        total_tokens += len(ids)
        for token_id in set(ids):
            document_freq[token_id] = document_freq.get(token_id, 0) + 1
    documents = len(reservoir)
    table = {
        str(token_id): math.log(documents / (1 + freq))
        for token_id, freq in document_freq.items()
    }
    return {
        "mode": "wiki-idf",
        "corpus": f"wikimedia/wikipedia {WIKI_REVISION}.{config}",
        "revision": WIKI_REVISION,
        "documents": documents,
        "tokens": total_tokens,
        "scanned_rows": seen,
        "seed": RESERVOIR_SEED,
        "formula": "idf(t) = log(N / (1 + df(t)))",
        "table": table,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", default="data/h9-selection/pairs.jsonl")
    parser.add_argument("--output-dir", default="data/h9-idf")
    parser.add_argument("--wiki-articles", type=int, default=20000)
    parser.add_argument("--langs", default="ru,en")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    encoder = load_gte_encoder(layer=12)

    result = ref_idf(Path(args.pairs), encoder)
    path = output_dir / "ref-idf.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    print(f"ref-idf: {len(result['table'])} tokens -> {path} ({digest[:16]}…)")

    for lang in args.langs.split(","):
        result = wiki_idf(f"{WIKI_REVISION}.{lang}", args.wiki_articles, encoder)
        path = output_dir / f"wiki-idf-{lang}.json"
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        print(
            f"wiki-idf-{lang}: {result['documents']} docs, "
            f"{len(result['table'])} tokens -> {path} ({digest[:16]}…)"
        )


if __name__ == "__main__":
    main()
