#!/usr/bin/env python3
"""H9-D1 item 1: document-count power estimate from pilot variability.

For each language and pair of variants (legacy vs GTE), resamples documents
with all their candidate rows together (E9-style) and recomputes both
Pearson correlations and their difference in every replicate. Reports:
- the observed difference and its bootstrap 95% interval (percentile);
- the fraction of replicates above the minimum useful gain (default 0.05);
- the smallest document count at which 80% of the resampled differences
  exceed the minimum useful gain, estimated by scaling the per-document
  contribution variance (normal approximation on Fisher-z).

Пилот оценивает только разброс; выводы об оптимальности — только после
полной выборки подбора (H9-D1).
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any


def pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2:
        return None
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True))
    var_x = sum((x - mean_x) ** 2 for x in xs)
    var_y = sum((y - mean_y) ** 2 for y in ys)
    if var_x == 0 or var_y == 0:
        return None
    return cov / math.sqrt(var_x * var_y)


def rows_by_doc(
    rows: list[dict[str, Any]], variant: str, layer: int | None = None
) -> dict[str, list[dict[str, Any]]]:
    return {
        doc_id: [
            row
            for row in rows
            if row["doc_id"] == doc_id
            and row["variant"] == variant
            and (layer is None or row["layer"] == layer)
        ]
        for doc_id in sorted({row["doc_id"] for row in rows})
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--min-gain", type=float, default=0.05)
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--bucket",
        default="513-8192",
        help="основная группа H9-D1: <=512 | 513-8192 | >8192 | all",
    )
    args = parser.parse_args()

    workdir = Path(args.workdir)
    rows = [
        json.loads(line)
        for line in (workdir / "analysis-rows.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.bucket != "all":
        rows = [row for row in rows if row.get("bucket") == args.bucket]
    rng = random.Random(args.seed)
    output: dict[str, Any] = {}

    # лучший GTE-слой по пилоту для каждой пары (язык, лимит): максимум
    # корреляции Пирсона по рядам пилота — ориентир, а не решение (H9-D1).
    gte_best: dict[str, tuple[str, int]] = {}
    for language in ("ru", "en"):
        for limit in (512, 8192):
            best: tuple[str, int] | None = None
            best_r = float("-inf")
            for layer in range(13):
                series = [
                    row
                    for row in rows
                    if row["lang"] == language
                    and row["variant"] == f"gte-{limit}"
                    and row["layer"] == layer
                ]
                value = pearson(
                    [row["f1_raw"] for row in series], [row["h"] for row in series]
                )
                if value is not None and value > best_r:
                    best_r, best = value, (f"gte-{limit}", layer)
            if best is not None:
                gte_best[language] = best

    for language in ("ru", "en"):
        language_rows = [row for row in rows if row["lang"] == language]
        if not language_rows or language not in gte_best:
            output[language] = {
                "variants": ["legacy"],
                "docs": len({row["doc_id"] for row in language_rows}),
                "rows": len(language_rows),
                "bucket": args.bucket,
                "note": "insufficient rows for a defined correlation (H9-D1)",
            }
            continue
        variants = ["legacy", gte_best[language][0]]
        legacy_docs = rows_by_doc(language_rows, "legacy")
        gte_docs = rows_by_doc(
            language_rows, gte_best[language][0], gte_best[language][1]
        )
        doc_ids = sorted(legacy_docs)
        differences: list[float] = []
        for _ in range(args.replicates):
            sample = rng.choices(doc_ids, k=len(doc_ids))
            legacy_rows = [
                row for doc_id in sample for row in legacy_docs[doc_id]
            ]
            gte_rows = [row for doc_id in sample for row in gte_docs[doc_id]]
            legacy_r = pearson(
                [row["f1_raw"] for row in legacy_rows],
                [row["h"] for row in legacy_rows],
            )
            gte_r = pearson(
                [row["f1_raw"] for row in gte_rows], [row["h"] for row in gte_rows]
            )
            if legacy_r is None or gte_r is None:
                continue
            differences.append(gte_r - legacy_r)
        if not differences:
            continue
        differences.sort()
        lower = differences[int(0.025 * len(differences))]
        upper = differences[int(0.975 * len(differences))]
        observed = differences[len(differences) // 2]
        # оценка минимального числа документов: стандартная ошибка разности
        # корреляций убывает как 1/√n; 80% мощности = разность + 1.28·SE ≥ margin
        std = (
            sum((value - sum(differences) / len(differences)) ** 2 for value in differences)
            / (len(differences) - 1)
        ) ** 0.5
        if observed >= args.min_gain:
            required = len(doc_ids)
        else:
            required = max(
                1,
                math.ceil(
                    len(doc_ids) * ((1.28 * std / (args.min_gain - observed)) ** 2)
                ),
            )
        output[language] = {
            "variants": variants,
            "docs": len(doc_ids),
            "rows": sum(len(rows) for rows in legacy_docs.values()),
            "bucket": args.bucket,
            "observed_median_difference": round(observed, 4),
            "bootstrap_95_interval": [round(lower, 4), round(upper, 4)],
            "replicates_above_gain": round(
                sum(1 for value in differences if value > args.min_gain)
                / len(differences),
                3,
            ),
            "required_docs_estimate": required,
            "min_gain": args.min_gain,
        }
        print(json.dumps({language: output[language]}, ensure_ascii=False), flush=True)

    (workdir / "power.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
