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
    parser.add_argument(
        "--layer",
        type=int,
        default=None,
        help="зафиксированный слой (holdout); None = автовыбор по строкам (диагностика)",
    )
    parser.add_argument(
        "--variants",
        default="legacy,gte-8192",
        help="пара сравнения (например, legacy,gte-8192 или gte-512,gte-8192)",
    )
    parser.add_argument(
        "--tag",
        default="",
        help="суффикс файлов analysis-rows (прогоны по судьям)",
    )
    args = parser.parse_args()

    workdir = Path(args.workdir)
    rows_file = (
        workdir / f"analysis-rows-{args.tag}.jsonl"
        if args.tag
        else workdir / "analysis-rows.jsonl"
    )
    rows = [
        json.loads(line)
        for line in rows_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.bucket != "all":
        rows = [row for row in rows if row.get("bucket") == args.bucket]
    rng = random.Random(args.seed)
    output: dict[str, Any] = {}
    variant_a, variant_b = args.variants.split(",")

    # слой варианта B: фиксированный или лучший по пилоту/выборке (диагностика)
    if variant_b.startswith("gte") and args.layer is None:
        # автовыбор только для диагностики, никогда для holdout
        layer_scores: dict[int, float] = {}
        for layer in range(13):
            series = [
                row
                for row in rows
                if row["variant"] == variant_b and row["layer"] == layer
            ]
            if len(series) < 2:
                continue
            value = pearson(
                [row["f1_raw"] for row in series], [row["h"] for row in series]
            )
            if value is not None:
                layer_scores[layer] = value
        if layer_scores:
            args.layer = max(layer_scores, key=lambda k: layer_scores[k])
    gte_layer = args.layer if variant_b.startswith("gte") else None
    gte_layer_a = args.layer if variant_a.startswith("gte") else None

    for language in ("ru", "en"):
        language_rows = [row for row in rows if row["lang"] == language]
        if not language_rows:
            continue
        variant_a_docs = rows_by_doc(language_rows, variant_a, gte_layer_a)
        variant_b_docs = rows_by_doc(language_rows, variant_b, gte_layer)
        doc_ids = sorted(variant_a_docs)
        differences: list[float] = []
        for _ in range(args.replicates):
            sample = rng.choices(doc_ids, k=len(doc_ids))
            a_rows = [row for doc_id in sample for row in variant_a_docs[doc_id]]
            b_rows = [row for doc_id in sample for row in variant_b_docs[doc_id]]
            a_r = pearson([row["f1_raw"] for row in a_rows], [row["h"] for row in a_rows])
            b_r = pearson([row["f1_raw"] for row in b_rows], [row["h"] for row in b_rows])
            if a_r is None or b_r is None:
                continue
            differences.append(b_r - a_r)
        if not differences:
            output[language] = {
                "variants": [variant_a, variant_b],
                "layer": gte_layer,
                "docs": len(doc_ids),
                "rows": sum(len(items) for items in variant_a_docs.values()),
                "bucket": args.bucket,
                "note": "no defined correlations (constant series or missing rows)",
            }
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
            "variants": [variant_a, variant_b],
            "layer": gte_layer,
            "docs": len(doc_ids),
            "rows": sum(len(items) for items in variant_a_docs.values()),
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

    power_file = workdir / (
        f"power-{args.tag}.json" if args.tag else "power.json"
    )
    power_file.write_text(
        json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
