#!/usr/bin/env python3
"""H9 (итерация 2): добавить пары парафраз из открытых датасетов в выборку.

Источники (лицензии MIT, отправка текстов судье — только вывод):
- RU: merionum/ru_paraphraser (text_1/text_2, class='paraphrase');
- EN: concretejungles/cola-paraphrased (original_text/text, label=1).

Каждая единица даёт два кандидата: ``para`` (C = парафраз, D = R = оригинал)
и ``unrel`` (C = парафраз ДРУГОЙ единицы — непохожий текст). Это закрывает
диапазон F1 ~0.2–0.95 реальными человеческими парами, которого не хватало
в итерации 1 (все пары были в [0.81, 1.0]).

Существующие строки файла пар не меняются; добавляются только отсутствующие.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

RANDOM_SEED = 42
UNITS_PER_LANG = 60
ROWS_URL = "https://datasets-server.huggingface.co/rows?dataset={ds}&config=default&split=train&offset={offset}&length=100"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fetch_units(
    dataset: str,
    lang: str,
    parquet_path: Path,
    exclude: set[str] | None = None,
    columns: tuple[str, str] = ("original_text", "text"),
) -> list[dict[str, str]]:
    """Детерминированная выборка единиц (оригинал, парафраз) из локального
    parquet. ``exclude`` — хеши текстов, которых нельзя брать (holdout)."""
    import pandas as pd  # type: ignore[import-untyped]

    frame = pd.read_parquet(parquet_path)
    units: list[dict[str, str]] = []
    for row in frame.to_dict(orient="records"):
        if lang == "ru":
            if str(row.get("class", "")).strip() != "1":  # 1 = парафраз
                continue
            original, paraphrase = str(row["text_1"]), str(row["text_2"])
        else:
            if int(row.get("label", 0)) != 1:
                continue
            original, paraphrase = str(row[columns[0]]), str(row[columns[1]])
        if not original.strip() or not paraphrase.strip():
            continue
        if exclude is not None and (
            sha256_text(original) in exclude or sha256_text(paraphrase) in exclude
        ):
            continue
        units.append({"original": original, "paraphrase": paraphrase})
    if len(units) < UNITS_PER_LANG:
        raise ValueError(f"only {len(units)} units found in {parquet_path}")
    rng = random.Random(RANDOM_SEED)
    return rng.sample(units, UNITS_PER_LANG)


def fetch_non_paraphrases(
    dataset: str,
    lang: str,
    parquet_path: Path,
    exclude: set[str] | None = None,
    columns: tuple[str, str] = ("sentence1", "sentence2"),
) -> list[dict[str, str]]:
    """Курируемые НЕ-парафразы (лексически близкие, разные по смыслу).
    RU: class='-1'; EN (PAWS/QQP): label=0. ``exclude`` — как в fetch_units."""
    import pandas as pd

    frame = pd.read_parquet(parquet_path)
    units: list[dict[str, str]] = []
    for row in frame.to_dict(orient="records"):
        if lang == "ru":
            if str(row.get("class", "")).strip() != "-1":
                continue
            original, distant = str(row["text_1"]), str(row["text_2"])
        else:
            if int(row.get("label", 0)) != 0:
                continue
            original, distant = str(row[columns[0]]), str(row[columns[1]])
        if not original.strip() or not distant.strip():
            continue
        if exclude is not None and (
            sha256_text(original) in exclude or sha256_text(distant) in exclude
        ):
            continue
        units.append({"original": original, "paraphrase": distant})
    if len(units) < UNITS_PER_LANG:
        raise ValueError(f"only {len(units)} non-paraphrases in {parquet_path}")
    rng = random.Random(RANDOM_SEED + 1)
    return rng.sample(units, UNITS_PER_LANG)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", default="data/h9-selection/pairs.jsonl")
    parser.add_argument("--manifest", default="data/h9-selection/pairs.meta.json")
    parser.add_argument("--workdir", default="reports/h9-selection")
    parser.add_argument(
        "--ru-parquet", default="/tmp/opencode/h9/ru_paraphraser.parquet"
    )
    parser.add_argument(
        "--en-parquet", default="/tmp/opencode/h9/cola_paraphrased.parquet"
    )
    parser.add_argument("--en-paws", default="/tmp/opencode/h9/paws.parquet")
    parser.add_argument(
        "--en-quora", default="/tmp/opencode/h9/quora-class.parquet"
    )
    parser.add_argument(
        "--exclude-pairs",
        default=None,
        help="файл пар, тексты которых нельзя брать (holdout vs выборка)",
    )
    args = parser.parse_args()

    exclude_hashes: set[str] | None = None
    if args.exclude_pairs:
        exclude_hashes = set()
        exclude_file = Path(args.exclude_pairs)
        for line in exclude_file.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            for field in ("candidate", "reference", "document"):
                exclude_hashes.add(sha256_text(row[field]))

    pairs_file = Path(args.pairs)
    existing = {
        (row["doc_id"], row["cand_id"])
        for row in (
            json.loads(line)
            for line in pairs_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    sources = [
        ("merionum/ru_paraphraser", "ru", "rupara", Path(args.ru_parquet), ("text_1", "text_2")),
        (
            "concretejungles/cola-paraphrased",
            "en",
            "enpara",
            Path(args.en_parquet),
            ("original_text", "text"),
        ),
        (
            "sentence-transformers/quora-duplicates",
            "en",
            "quora",
            Path(args.en_quora),
            ("sentence1", "sentence2"),
        ),
    ]
    added = 0
    holdout_mode = exclude_hashes is not None
    with pairs_file.open("a", encoding="utf-8") as handle:
        for dataset, lang, prefix, parquet_path, columns in sources:
            print(f"loading {dataset} from {parquet_path}", flush=True)
            units = fetch_units(dataset, lang, parquet_path, exclude_hashes, columns)
            prefix = f"{prefix}h" if holdout_mode else prefix
            for index, unit in enumerate(units):
                rows = [
                    ("para", unit["paraphrase"]),
                    ("unrel", units[(index + 1) % len(units)]["paraphrase"]),
                ]
                for cand_id, candidate in rows:
                    doc_id = f"{prefix}-{index}"
                    if (doc_id, cand_id) in existing:
                        continue
                    row = {
                        "doc_id": doc_id,
                        "lang": lang,
                        "cand_id": cand_id,
                        "system": f"{cand_id}@{prefix}",
                        "document": unit["original"],
                        "reference": unit["original"],
                        "candidate": candidate,
                        "cand_sha256": sha256_text(candidate),
                        "doc_sha256": sha256_text(unit["original"]),
                        "ref_sha256": sha256_text(unit["original"]),
                    }
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    handle.flush()
                    added += 1
    print(f"added {added} paraphrase pairs to {pairs_file}")

    # -- курируемые не-парафразы (лексически близкие, разные по смыслу) -------
    non_para_sources = [
        ("merionum/ru_paraphraser", "ru", "rupara", Path(args.ru_parquet), ("text_1", "text_2")),
        (
            "google-research-datasets/paws",
            "en",
            "enpara",
            Path(args.en_paws),
            ("sentence1", "sentence2"),
        ),
        (
            "sentence-transformers/quora-duplicates",
            "en",
            "quora",
            Path(args.en_quora),
            ("sentence1", "sentence2"),
        ),
    ]
    added_npara = 0
    with pairs_file.open("a", encoding="utf-8") as handle:
        for dataset, lang, prefix, parquet_path, columns in non_para_sources:
            print(f"loading non-paraphrases from {parquet_path}", flush=True)
            units = fetch_non_paraphrases(
                dataset, lang, parquet_path, exclude_hashes, columns
            )
            prefix = f"{prefix}h" if holdout_mode else prefix
            for index, unit in enumerate(units):
                doc_id = f"{prefix}n-{index}"
                if (doc_id, "npara") in existing:
                    continue
                row = {
                    "doc_id": doc_id,
                    "lang": lang,
                    "cand_id": "npara",
                    "system": f"npara@{prefix}",
                    "document": unit["original"],
                    "reference": unit["original"],
                    "candidate": unit["paraphrase"],
                    "cand_sha256": sha256_text(unit["paraphrase"]),
                    "doc_sha256": sha256_text(unit["original"]),
                    "ref_sha256": sha256_text(unit["original"]),
                }
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
                added_npara += 1
    print(f"added {added_npara} non-paraphrase pairs to {pairs_file}")

    manifest_file = Path(args.manifest)
    if manifest_file.exists():
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        manifest["h9_v2_paraphrase_subset"] = {
            "sources": [
                {
                    "dataset": "merionum/ru_paraphraser",
                    "license": "MIT",
                    "lang": "ru",
                    "units": UNITS_PER_LANG,
                    "rule": "class='1' (парафраз); deterministic sample seed 42",
                },
                {
                    "dataset": "concretejungles/cola-paraphrased",
                    "license": "MIT",
                    "lang": "en",
                    "units": UNITS_PER_LANG,
                    "rule": (
                        "label=1 (грамматическая приемлемость парафраза, "
                        "не парафразность); seed 42"
                    ),
                },
                {
                    "dataset": "sentence-transformers/quora-duplicates",
                    "license": "QQP terms (research use)",
                    "lang": "en",
                    "units": UNITS_PER_LANG,
                    "rule": "label=1 (дубликаты вопросов); seed 42",
                },
            ],
            "non_paraphrase_sources": [
                {
                    "dataset": "merionum/ru_paraphraser",
                    "license": "MIT",
                    "lang": "ru",
                    "units": UNITS_PER_LANG,
                    "rule": "class='-1' (не-парафраз); seed 43",
                },
                {
                    "dataset": "google-research-datasets/paws",
                    "license": "other (research use)",
                    "lang": "en",
                    "units": UNITS_PER_LANG,
                    "rule": "label=0 (не-парафраз, высокое лексическое перекрытие); seed 43",
                },
                {
                    "dataset": "sentence-transformers/quora-duplicates",
                    "license": "QQP terms (research use)",
                    "lang": "en",
                    "units": UNITS_PER_LANG,
                    "rule": "label=0 (не-дубликаты вопросов); seed 43",
                },
            ],
            "mapping": {
                "D": "original text",
                "R": "original text",
                "C_para": "paraphrase of the same unit",
                "C_unrel": "paraphrase of another unit (unrelated)",
                "C_npara": "curated non-paraphrase (lexically close, different meaning)",
            },
            "purpose": (
                "F1 coverage with human-authored pairs incl. adversarial "
                "non-paraphrases; short (<=512) bucket only — does not affect "
                "the primary-group layer choice (H9-D3)"
            ),
            "permission": (
                "MIT / research-use; judge sees texts for inference only"
            ),
            "seed": RANDOM_SEED,
        }
        manifest_file.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
