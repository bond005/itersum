#!/usr/bin/env python3
"""H9-D5: build public BERTScore pairs / собрать открытые пары BERTScore.

Пары и оценки Mistral соединяются по ключу и хешам обоих текстов.
Join Mistral ratings by pair ID and verify both texts before export.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

# doc_id → (источник, лицензия, публичный) — longest match first:
# "enparan-" (PAWS) должно проверяться раньше "enpara-" (CoLA).
_SOURCE_RULES: list[tuple[str, str, str, bool]] = [
    ("gazeta-", "IlyaGusev/gazeta", "personal non-commercial use", False),
    ("multinews-h", "alexfabbri/multi_news", "other (research use)", False),
    ("multinews-", "alexfabbri/multi_news", "other (research use)", False),
    ("ruparahn-", "merionum/ru_paraphraser (class=-1)", "MIT", True),
    ("ruparan-", "merionum/ru_paraphraser (class=-1)", "MIT", True),
    ("ruparah-", "merionum/ru_paraphraser (class=1)", "MIT", True),
    ("rupara-", "merionum/ru_paraphraser (class=1)", "MIT", True),
    ("enparahn-", "google-research-datasets/paws (label=0)", "other", False),
    ("enparan-", "google-research-datasets/paws (label=0)", "other", False),
    ("enparah-", "concretejungles/cola-paraphrased (label=1)", "MIT", True),
    ("enpara-", "concretejungles/cola-paraphrased (label=1)", "MIT", True),
    ("quorahn-", "sentence-transformers/quora-duplicates (label=0)", "QQP terms", False),
    ("quorah-", "sentence-transformers/quora-duplicates (label=1)", "QQP terms", False),
    ("quoran-", "sentence-transformers/quora-duplicates (label=0)", "QQP terms", False),
    ("quora-", "sentence-transformers/quora-duplicates (label=1)", "QQP terms", False),
]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def source_of(doc_id: str) -> tuple[str, str, bool] | None:
    for prefix, source, license_name, public in _SOURCE_RULES:
        if doc_id.startswith(prefix):
            return source, license_name, public
    return None


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def collect_rows(pairs_files: dict[str, Path]) -> list[dict[str, Any]]:
    """Select open sources / отобрать пары из разрешённых источников."""
    rows = []
    for split, pairs_file in pairs_files.items():
        for pair in load_jsonl(pairs_file):
            source = source_of(pair["doc_id"])
            if source is None:
                raise ValueError(f"no source rule for doc_id {pair['doc_id']!r}")
            if source[2]:
                rows.append({**pair, "split": split})
    return rows


def write_dataset(rows: list[dict[str, Any]], output_dir: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    output_dir.mkdir(parents=True, exist_ok=True)
    schema = pa.schema(
        [
            ("reference", pa.string()),
            ("candidate", pa.string()),
            ("q_mistral", pa.float64()),
            ("doc_id", pa.string()),
            ("cand_id", pa.string()),
        ]
    )
    checksums: list[str] = []
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((row["lang"], row["split"]), []).append(row)
    for (lang, split), group in sorted(groups.items()):
        fields = schema
        if lang.endswith("_long") and "quality" in group[0]:
            fields = pa.schema([*schema, ("q_glm", pa.float64()), ("quality", pa.float64())])
        table = pa.Table.from_pylist(group, schema=fields)
        path = output_dir / lang / f"{split}-00000-of-00001.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        checksums.append(f"{digest}  {path.relative_to(output_dir)}")
        print(f"wrote {len(group):5d} rows -> {path}")
    checksums.sort()
    (output_dir / "checksums.sha256").write_text("\n".join(checksums) + "\n")


def attach_scores(rows: list[dict[str, Any]], path: Path) -> None:
    """Join frozen scores by verified pair / добавить оценки после проверки текстов."""
    scores = {(r["doc_id"], r["cand_id"]): r for r in load_jsonl(path)}
    for row in rows:
        key = row["doc_id"], row["cand_id"]
        score = scores[key]
        if score["ref_sha256"] != sha256_text(row["reference"]) or score[
            "cand_sha256"
        ] != sha256_text(row["candidate"]):
            raise ValueError(f"score hash mismatch for {key}")
        row["q_mistral"] = score["q_mistral"]


def check_long_pair(row: dict[str, Any], count: Callable[[str], int]) -> None:
    """Check both lengths / проверить длину обеих сторон."""
    for field in ("reference", "candidate"):
        if not 600 <= count(row[field]) <= 8192:
            raise ValueError(f"invalid length for {row['doc_id']} {field}")


def align_mtrag(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep translations together / Сохранить разбиение для переводов."""
    languages: dict[tuple[str, str], set[str]] = {}
    splits: dict[str, str] = {}
    for row in rows:
        doc = row["doc_id"]
        conversation = doc.split("<::>")[0]
        if splits.setdefault(conversation, row["split"]) != row["split"]:
            raise ValueError(f"conversation alignment failed: {doc}")
        languages.setdefault((doc, row["cand_id"]), set()).add(row["lang"])
    if len(rows) != 2 * len(languages) or any(v != {"ru", "en"} for v in languages.values()):
        raise ValueError("translation alignment failed")
    return [{**r, "lang": r["lang"] + "_mtrag"} for r in rows]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection-pairs", default="data/h9-selection/pairs.jsonl")
    parser.add_argument("--holdout-pairs", default="data/h9-holdout/pairs.jsonl")
    parser.add_argument("--output", default="data/h9-dataset/bertscore-text-pairs")
    parser.add_argument("--scores", default="data/h9-public-scores.jsonl")
    parser.add_argument("--long-pairs", default="data/h9-long-public.jsonl")
    parser.add_argument("--mtrag", default="data/h9-mtrag-public.jsonl")
    args = parser.parse_args()

    rows = collect_rows(
        {"selection": Path(args.selection_pairs), "holdout": Path(args.holdout_pairs)}
    )
    attach_scores(rows, Path(args.scores))
    if len(rows) != 600:
        raise SystemExit(f"expected 600 pairs, got {len(rows)}")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        "Alibaba-NLP/gte-multilingual-base",
        revision="9bbca17d9273fd0d03d5725c7a4b0f6b45142062",
        trust_remote_code=False,
    )
    long_rows = load_jsonl(Path(args.long_pairs))
    for row in long_rows:
        check_long_pair(row, lambda text: len(tokenizer.encode(text)))
        row["lang"] += "_long"
    rows.extend(long_rows)
    rows.extend(align_mtrag(load_jsonl(Path(args.mtrag))))
    write_dataset(rows, Path(args.output))
    print(f"total rows: {len(rows)}")


if __name__ == "__main__":
    main()
