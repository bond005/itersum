#!/usr/bin/env python3
"""H9-D5: собрать датасет подбора конфигурации BERTScore (parquet + карточка).

Читает артефакты прогонов: файлы пар (выборка/контрольная), разметку судей
(GLM и Mistral) и строки анализа (F1 замороженных вариантов, длины GTE).
Публикуемые тексты — только MIT-источники; строки с ограниченной лицензией
(Multi-News, PAWS, QQP) попадают в конфиг ``restricted`` БЕЗ текстов.

Выход: data/h9-dataset/bertscore-text-pairs/{ru,en,restricted}/*.parquet,
checksums.sha256 и README.md (карточка, EN — README_ru.md дополняется
отдельно). Запускать после финального анализа выборки и контрольной.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

# doc_id → (источник, лицензия, публичный) — longest match first:
# "enparan-" (PAWS) должно проверяться раньше "enpara-" (CoLA).
_SOURCE_RULES: list[tuple[str, str, str, bool]] = [
    ("gazeta-h", "IlyaGusev/gazeta", "MIT", True),
    ("gazeta-", "IlyaGusev/gazeta", "MIT", True),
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

JUDGE_COLUMNS = (
    "s",
    "f",
    "h",
    "n_questions",
    "n_claims",
    "status",
    "reason",
    "settings_hash",
)
SCHEMA_COLUMNS = [
    "doc_id",
    "lang",
    "split",
    "source_dataset",
    "license",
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


def source_of(doc_id: str) -> tuple[str, str, bool] | None:
    for prefix, source, license_name, public in _SOURCE_RULES:
        if doc_id.startswith(prefix):
            return source, license_name, public
    return None


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_labels(workdir: Path, judge: str) -> dict[tuple[str, str], dict[str, Any]]:
    """Метки судьи по (doc_id, cand_id); пропуски по статусу сохраняются."""
    result: dict[tuple[str, str], dict[str, Any]] = {}
    direct = workdir / f"labels-{judge}.jsonl"
    paths = [direct] if direct.exists() else sorted(workdir.glob(f"labels-{judge}-w*.jsonl"))
    for path in paths:
        for row in load_jsonl(path):
            result[(row["doc_id"], row["cand_id"])] = row
    return result


def load_f1(analysis_dir: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """F1 замороженных вариантов по (doc_id, cand_id) из analysis-rows."""
    result: dict[tuple[str, str], dict[str, Any]] = {}
    path = analysis_dir / "analysis-rows.jsonl"
    if not path.exists():
        return result
    for row in load_jsonl(path):
        key = (row["doc_id"], row["cand_id"])
        entry = result.setdefault(key, {})
        if row["variant"] == "legacy" and row["layer"] is None:
            entry["f1_legacy"] = float(row["f1_raw"])
        elif row["variant"] == "gte-512" and row["layer"] == FROZEN_LAYER:
            entry["f1_gte512_L"] = float(row["f1_raw"])
        elif row["variant"] == "gte-8192" and row["layer"] == FROZEN_LAYER:
            entry["f1_gte8192_L"] = float(row["f1_raw"])
        entry["bucket"] = row.get("bucket", "")
        entry["max_side"] = row.get("max_side")
    return result


FROZEN_LAYER = 1  # H9-D3: общий слой, зафиксированный до контрольной выборки


def collect_rows(
    pairs_files: list[Path],
    label_sets: dict[str, dict[tuple[str, str], dict[str, Any]]],
    f1_sets: dict[Path, dict[tuple[str, str], dict[str, float]]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    dropped = 0
    seen: set[tuple[str, str, str]] = set()
    for pairs_file in pairs_files:
        split = "selection" if "selection" in str(pairs_file) else "holdout"
        analysis_key = pairs_file.parent.parent / (
            "h9-selection" if split == "selection" else "h9-holdout"
        )
        f1_lookup = f1_sets.get(analysis_key, {})
        for pair in load_jsonl(pairs_file):
            doc_id = pair["doc_id"]
            cand_id = pair["cand_id"]
            if (split, doc_id, cand_id) in seen:
                continue
            seen.add((split, doc_id, cand_id))
            source = source_of(doc_id)
            if source is None:
                raise ValueError(f"no source rule for doc_id {doc_id!r}")
            source_dataset, license_name, public = source
            if not public:
                dropped += 1
                continue
            key = (doc_id, cand_id)
            glm = label_sets["glm"].get(key, {})
            mistral = label_sets["mistral"].get(key, {})
            f1 = f1_lookup.get(key, {})
            rows.append(
                {
                    "doc_id": doc_id,
                    "lang": pair["lang"],
                    "split": split,
                    "source_dataset": source_dataset,
                    "license": license_name,
                    "cand_id": cand_id,
                    "generator": pair.get("system", cand_id),
                    "document": pair["document"],
                    "reference": pair["reference"],
                    "candidate": pair["candidate"],
                    "doc_sha256": pair["doc_sha256"],
                    "ref_sha256": pair["ref_sha256"],
                    "cand_sha256": pair["cand_sha256"],
                    "s": glm.get("s"),
                    "f": glm.get("f"),
                    "h": glm.get("h"),
                    "s_mistral": mistral.get("s"),
                    "f_mistral": mistral.get("f"),
                    "h_mistral": mistral.get("h"),
                    "n_questions": glm.get("n_questions"),
                    "n_claims": glm.get("n_claims"),
                    "status": glm.get("status"),
                    "reason": glm.get("reason"),
                    "settings_hash": glm.get("settings_hash"),
                    "gte_cand_tokens": None,
                    "gte_ref_tokens": None,
                    "bucket": f1.get("bucket", ""),
                    "f1_legacy": f1.get("f1_legacy"),
                    "f1_gte512_L": f1.get("f1_gte512_L"),
                    "f1_gte8192_L": f1.get("f1_gte8192_L"),
                }
            )
    if dropped:
        print(f"dropped {dropped} non-MIT rows (not in the release)")
    return rows


def write_dataset(rows: list[dict[str, Any]], output_dir: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    output_dir.mkdir(parents=True, exist_ok=True)
    schema = pa.schema(
        [
            ("doc_id", pa.string()),
            ("lang", pa.string()),
            ("split", pa.string()),
            ("source_dataset", pa.string()),
            ("license", pa.string()),
            ("cand_id", pa.string()),
            ("generator", pa.string()),
            ("document", pa.string()),
            ("reference", pa.string()),
            ("candidate", pa.string()),
            ("doc_sha256", pa.string()),
            ("ref_sha256", pa.string()),
            ("cand_sha256", pa.string()),
            ("s", pa.float64()),
            ("f", pa.float64()),
            ("h", pa.float64()),
            ("s_mistral", pa.float64()),
            ("f_mistral", pa.float64()),
            ("h_mistral", pa.float64()),
            ("n_questions", pa.int64()),
            ("n_claims", pa.int64()),
            ("status", pa.string()),
            ("reason", pa.string()),
            ("settings_hash", pa.string()),
            ("gte_cand_tokens", pa.int64()),
            ("gte_ref_tokens", pa.int64()),
            ("bucket", pa.string()),
            ("f1_legacy", pa.float64()),
            ("f1_gte512_L", pa.float64()),
            ("f1_gte8192_L", pa.float64()),
        ]
    )
    checksums: list[str] = []
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((row["lang"], row["split"]), []).append(row)
    for (lang, split), group in sorted(groups.items()):
        table = pa.Table.from_pylist(group, schema=schema)
        path = output_dir / lang / f"{split}-00000-of-00001.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        checksums.append(f"{digest}  {path.relative_to(output_dir)}")
        print(f"wrote {len(group):5d} rows -> {path}")
    checksums.sort()
    (output_dir / "checksums.sha256").write_text("\n".join(checksums) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection-pairs", default="data/h9-selection/pairs.jsonl")
    parser.add_argument("--holdout-pairs", default="data/h9-holdout/pairs.jsonl")
    parser.add_argument("--selection-workdir", default="reports/h9-selection")
    parser.add_argument("--holdout-workdir", default="reports/h9-holdout")
    parser.add_argument("--output", default="data/h9-dataset/bertscore-text-pairs")
    args = parser.parse_args()

    label_sets = {
        "glm": {
            **load_labels(Path(args.selection_workdir), "glm-sel"),
            **load_labels(Path(args.holdout_workdir), "glm-holdout"),
        },
        "mistral": load_labels(Path(args.holdout_workdir), "mistral"),
    }
    f1_sets = {
        Path(args.selection_workdir): load_f1(Path(args.selection_workdir)),
        Path(args.holdout_workdir): load_f1(Path(args.holdout_workdir)),
    }
    rows = collect_rows(
        [Path(args.selection_pairs), Path(args.holdout_pairs)],
        label_sets,
        f1_sets,
    )
    if not rows:
        raise SystemExit("no rows collected — run the analyses first")

    # Длины сторон GTE (со спецтокенами, без усечения) — ленивый [eval]-энкодер.
    from itersum.evaluation.gte import load_gte_encoder
    from itersum.evaluation.windows import safe_token_count

    encoder = load_gte_encoder(layer=FROZEN_LAYER)
    for row in rows:
        row["gte_cand_tokens"] = safe_token_count(encoder.tokenizer, row["candidate"] or "")
        row["gte_ref_tokens"] = safe_token_count(encoder.tokenizer, row["reference"] or "")

    write_dataset(rows, Path(args.output))
    print(f"total rows: {len(rows)}")


if __name__ == "__main__":
    main()
