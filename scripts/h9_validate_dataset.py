#!/usr/bin/env python3
"""H9-D5: проверить собранный датасет подбора конфигурации BERTScore.

Check public pairs and checksums / проверка открытых пар и контрольных сумм.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

SCHEMA_COLUMNS = ["reference", "candidate", "q_mistral", "doc_id", "cand_id"]


def validate(dataset_dir: Path) -> list[str]:
    """Validate the public export / проверить открытый набор."""
    import pyarrow.parquet as pq

    errors: list[str] = []
    files = sorted(dataset_dir.glob("*/*.parquet"))
    if not files:
        return ["no parquet files found"]
    seen = set()
    texts: dict[str, str] = {}
    for parquet in files:
        table = pq.read_table(parquet)
        lang = parquet.parent.name
        paired = lang.endswith("_long") and "quality" in table.column_names
        if table.column_names != SCHEMA_COLUMNS + (["q_glm", "quality"] if paired else []):
            errors.append(f"{parquet.name}: unexpected columns")
            continue
        split = parquet.name.split("-")[0]
        if split not in ("selection", "holdout"):
            errors.append(f"bad split {split}")
        for row in table.to_pylist():
            doc, kind = row["doc_id"], row["cand_id"]
            key = lang, doc, kind
            if key in seen:
                errors.append(f"duplicate row {key}")
            seen.add(key)
            prefixes = {"ru": ("rupara-", "ruparah-"), "en": ("enpara-", "enparah-")}
            if lang in ("ru_mtrag", "en_mtrag") and kind in (
                "qwen3-8b",
                "meno-lite-0.1-IQ3_M",
                "gemma-4-E4B-it-Q3_K_M",
            ):
                allowed = (doc,) if re.fullmatch(r"[a-f0-9]{32}<::>\d+", doc or "") else ()
            elif lang in ("ru_long", "en_long") and kind in ("rewrite", "partial", "tail_swap"):
                allowed = (f"long-{lang[:2]}",)
            elif kind == "npara" and lang == "ru":
                allowed = ("ruparan-", "ruparahn-")
            else:
                allowed = prefixes.get(lang, ()) if kind in ("para", "unrel") else ()
            if not (doc or "").startswith(allowed):
                errors.append(f"unapproved source for {key}")
            if row["q_mistral"] not in {i / 10 for i in range(11)}:
                errors.append(f"invalid q_mistral for {key}")
            if paired and (
                row["q_glm"] not in {i / 10 for i in range(11)}
                or row["q_mistral"] is None
                or row["quality"] != round((row["q_glm"] + row["q_mistral"]) / 2, 2)
            ):
                errors.append(f"invalid quality for {key}")
            for field in ("reference", "candidate"):
                text = row[field] or ""
                if not text.strip():
                    errors.append(f"empty {field} for {key}")
                if lang.endswith("_mtrag") and field == "candidate":
                    # Different conversations may elicit the same generic refusal.
                    continue
                if texts.setdefault(text, split) != split:
                    errors.append(f"text shared across splits: {key}")
    checksums_path = dataset_dir / "checksums.sha256"
    if not checksums_path.exists():
        errors.append("checksums.sha256 missing")
    else:
        expected_lines = set(checksums_path.read_text(encoding="utf-8").splitlines())
        for parquet in files:
            digest = hashlib.sha256(parquet.read_bytes()).hexdigest()
            line = f"{digest}  {parquet.relative_to(dataset_dir)}"
            if line not in expected_lines:
                errors.append(f"checksum missing for {parquet.relative_to(dataset_dir)}")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/h9-dataset/bertscore-text-pairs")
    args = parser.parse_args()
    errors = validate(Path(args.dataset))
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
    print(f"dataset at {args.dataset} is valid")


if __name__ == "__main__":
    main()
