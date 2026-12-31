#!/usr/bin/env python3
"""H9-D5: проверить собранный датасет подбора конфигурации BERTScore.

Проверяет схему, отсутствие дублей, совпадение хешей текстов, правило
«restricted без текстов», лицензии строк и файл контрольных сумм.
Выход 0 — датасет корректен; иначе ненулевой код с описанием нарушений.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Any

SCHEMA_COLUMNS = [
    "doc_id",
    "lang",
    "split",
    "source_dataset",
    "license",
    "public",
    "cand_id",
    "generator",
    "document",
    "reference",
    "candidate",
    "doc_sha256",
    "ref_sha256",
    "cand_sha256",
    "s",
    "f",
    "h",
    "s_mistral",
    "f_mistral",
    "h_mistral",
    "n_questions",
    "n_claims",
    "status",
    "reason",
    "settings_hash",
    "gte_cand_tokens",
    "gte_ref_tokens",
    "bucket",
    "f1_legacy",
    "f1_gte512_L",
    "f1_gte8192_L",
]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_rows(dataset_dir: Path) -> list[tuple[Path, list[dict[str, Any]]]]:
    import pandas as pd  # type: ignore[import-untyped]

    groups: list[tuple[Path, list[dict[str, Any]]]] = []
    for parquet in sorted(dataset_dir.glob("*/*.parquet")):
        frame = pd.read_parquet(parquet)
        groups.append((parquet, frame.to_dict(orient="records")))
    return groups


def validate(dataset_dir: Path) -> list[str]:
    errors: list[str] = []
    groups = read_rows(dataset_dir)
    if not groups:
        return ["no parquet files found"]
    seen_keys: set[tuple[str, str, str]] = set()
    for parquet, rows in groups:
        config = parquet.parent.name
        for row in rows:
            key = (str(row["doc_id"]), str(row["cand_id"]), str(row["split"]))
            if key in seen_keys:
                errors.append(f"duplicate row {key}")
            seen_keys.add(key)
            if set(row.keys()) != set(SCHEMA_COLUMNS):
                errors.append(
                f"{parquet.name}: unexpected columns "
                f"{set(row.keys()) ^ set(SCHEMA_COLUMNS)}"
            )
            if config == "restricted":
                if any(
                    (row.get(column) or "").strip()
                    for column in ("document", "reference", "candidate")
                ):
                    errors.append(f"{parquet.name}: restricted row {key} contains texts")
            else:
                if row.get("license") != "MIT":
                    errors.append(
                    f"{parquet.name}: public row {key} "
                    f"with license {row.get('license')}"
                )
                for column in ("document", "reference", "candidate"):
                    text = str(row.get(column) or "")
                    digest = sha256_text(text)
                    hash_column = {
                        "document": "doc_sha256",
                        "reference": "ref_sha256",
                        "candidate": "cand_sha256",
                    }[column]
                    expected = row.get(hash_column)
                    if expected is not None and digest != expected:
                        errors.append(f"{parquet.name}: hash mismatch for {key} {column}")
                if row.get("public") is not True:
                    errors.append(f"{parquet.name}: public row {key} marked private")
            if row.get("lang") not in ("ru", "en"):
                errors.append(f"{parquet.name}: bad lang {row.get('lang')}")
            if row.get("split") not in ("selection", "holdout"):
                errors.append(f"{parquet.name}: bad split {row.get('split')}")
    checksums_path = dataset_dir / "checksums.sha256"
    if not checksums_path.exists():
        errors.append("checksums.sha256 missing")
    else:
        expected_lines = set(checksums_path.read_text(encoding="utf-8").splitlines())
        for parquet, _ in groups:
            digest = hashlib.sha256(parquet.read_bytes()).hexdigest()
            line = f"{digest}  {parquet.relative_to(dataset_dir)}"
            if line not in expected_lines:
                errors.append(f"checksum missing for {parquet.relative_to(dataset_dir)}")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/h9-dataset/bertscore-pairs")
    args = parser.parse_args()
    errors = validate(Path(args.dataset))
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
    print(f"dataset at {args.dataset} is valid")


if __name__ == "__main__":
    main()
