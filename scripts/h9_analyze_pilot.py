#!/usr/bin/env python3
"""H9-D3 pilot analysis: lengths, layer sweep, correlations with the judge.

Reads the pilot pairs and the GLM labels and computes:
- GTE tokenizer lengths with special tokens for C and R, bucketed ≤512,
  513–8 192, >8 192 (maximum side) per language (H9-D1 item 3);
- raw BERTScore F1 (and GTE P/R diagnostics) for every layer 0..12 of both
  GTE variants (512 and 8 192 limits) and the legacy E2/E3 default;
- Pearson and Spearman correlation of raw F1 with H_GLM per language and
  variant over the primary group (pairs with max side > 512), plus
  within-document correlations;
- relabel variability if a second labelling run is present.

Прогресс логируется с flush (слои и языки — фазы). Результаты пишутся в
``<workdir>/analysis.json`` и ``<workdir>/analysis-rows.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

from itersum.evaluation.gte import GTE_LIMIT
from itersum.evaluation.metrics import BertsConfig, compute_metrics
from itersum.evaluation.windows import safe_token_count


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2:
        return None
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True))
    var_x = sum((x - mean_x) ** 2 for x in xs)
    var_y = sum((y - mean_y) ** 2 for y in ys)
    if var_x == 0 or var_y == 0:
        return None  # постоянный ряд: корреляция не определена (H9-D3)
    return cov / math.sqrt(var_x * var_y)


def spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2:
        return None

    def ranks(values: list[float]) -> list[float]:
        order = sorted(range(len(values)), key=lambda i: values[i])
        result = [0.0] * len(values)
        for position, index in enumerate(order):
            result[index] = float(position)
        return result

    return pearson(ranks(xs), ranks(ys))


def layer_choice(
    primary_correlations: list[dict[str, Any]],
    timing: dict[tuple[str, int | None], float],
    variant_name: str = "gte-8192",
) -> dict[str, Any]:
    """H9-D3: общий слой для двух языков по основной группе (513–8 192).

    Для каждого слоя усредняются корреляции Пирсона языков (где определены);
    выбирается максимум среднего; при равенстве — меньшее время, затем
    меньший номер слоя. Ряд с неопределённой корреляцией пропускается.
    """
    per_layer: dict[int, list[float]] = {}
    for row in primary_correlations:
        if row["variant"] != variant_name or row["pearson"] is None:
            continue
        layer = row["layer"]
        if layer is not None:
            per_layer.setdefault(layer, []).append(float(row["pearson"]))
    best_layer: int | None = None
    best_key: tuple[float, float, int] | None = None
    for layer, values in sorted(per_layer.items()):
        average = sum(values) / len(values)
        elapsed = timing.get((variant_name, layer), 0.0)
        key = (average, -elapsed, -layer)  # больше r, меньше время, меньше слой
        if best_key is None or key > best_key:
            best_key, best_layer = key, layer
    return {
        "variant": variant_name,
        "layer": best_layer,
        "per_layer_means": {
            layer: round(sum(values) / len(values), 4)
            for layer, values in sorted(per_layer.items())
        },
        "criterion": "max mean primary-group Pearson (ru+en), tie: time then layer",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", default="data/h9-pilot/pairs.jsonl")
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--judge", default="glm")
    parser.add_argument("--relabel-judge", default="")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--tag",
        default="",
        help="суффикс имён выходных файлов (для параллельных прогонов по судьям)",
    )
    parser.add_argument(
        "--encoder",
        default="gte",
        help="оконный энкодер: gte (по умолчанию) | bge-m3 (H9-D7)",
    )
    args = parser.parse_args()
    tag = f"-{args.tag}" if args.tag else ""

    pairs = load_jsonl(Path(args.pairs))
    if args.limit:
        pairs = pairs[: args.limit]
    workdir = Path(args.workdir)
    labels_path = workdir / f"labels-{args.judge}.jsonl"
    labels: list[dict[str, Any]] = []
    if labels_path.exists():
        labels = load_jsonl(labels_path)
    else:  # пофайловые результаты воркеров (labels-<judge>-w*.jsonl)
        for path in sorted(workdir.glob(f"labels-{args.judge}-w*.jsonl")):
            labels.extend(load_jsonl(path))
    if not labels:
        raise SystemExit(
            f"no labels found under {workdir} for judge {args.judge} — run h9_label.py first"
        )
    by_key = {
        (row["doc_id"], row["cand_id"]): row
        for row in labels
        if row.get("status") == "ok"
    }

    print("phase gte-tokenizer: loading encoder", flush=True)
    from itersum.evaluation.gte import BGE_NUM_LAYERS, load_bge_encoder, load_gte_encoder
    from itersum.evaluation.windows import GTE_NUM_LAYERS

    if args.encoder == "bge-m3":
        encoder = load_bge_encoder(layer=0)
        num_layers = BGE_NUM_LAYERS
    else:
        encoder = load_gte_encoder(layer=0)
        num_layers = GTE_NUM_LAYERS
    variant_prefix = "bge" if args.encoder == "bge-m3" else "gte"

    # Legacy tokenizers (E2 defaults) — H9-D1 item 3 measures both tokenizers.
    legacy_tokenizers: dict[str, Any] = {}
    from itersum.evaluation.metrics import _get_bert_scorer, resolve_berts_config

    for language in ("ru", "en"):
        resolved = resolve_berts_config(None, language)
        scorer = _get_bert_scorer(resolved, language)
        legacy_tokenizers[language] = scorer._tokenizer
    print(
        f"phase legacy-tokenizers: "
        f"{ {k: type(v).__name__ for k, v in legacy_tokenizers.items()} }",
        flush=True,
    )

    # -- H9-D1 item 3: lengths with special tokens, buckets by max side ------
    length_rows: list[dict[str, Any]] = []
    buckets = {"<=512": 0, "513-8192": 0, ">8192": 0}
    for row in pairs:
        cand_len = safe_token_count(encoder.tokenizer, row["candidate"])
        ref_len = safe_token_count(encoder.tokenizer, row["reference"])
        legacy = legacy_tokenizers[row["lang"]]
        maximum = max(cand_len, ref_len)
        bucket = "<=512" if maximum <= 512 else ("513-8192" if maximum <= GTE_LIMIT else ">8192")
        buckets[bucket] += 1
        length_rows.append(
            {
                "doc_id": row["doc_id"],
                "cand_id": row["cand_id"],
                "lang": row["lang"],
                "gte_cand_tokens": cand_len,
                "gte_ref_tokens": ref_len,
                "gte_max_side": maximum,
                "legacy_cand_tokens": safe_token_count(legacy, row["candidate"]),
                "legacy_ref_tokens": safe_token_count(legacy, row["reference"]),
                "bucket": bucket,
            }
        )
    per_language: dict[str, dict[str, int]] = {}
    for row in length_rows:
        per_language.setdefault(row["lang"], {"<=512": 0, "513-8192": 0, ">8192": 0})[
            row["bucket"]
        ] += 1
    print(f"phase lengths: {json.dumps(per_language)}", flush=True)

    # -- BERTScore sweep ------------------------------------------------------
    # Легаси — штатный путь compute_metrics; GTE — один проход модели на пару
    # и лимит с раскладкой по всем слоям (windowed_gte_match_layers, H9-D3).
    from itersum.evaluation.windows import windowed_gte_match_layers

    gte_encoder = encoder  # уже загружен для длин
    score_rows: list[dict[str, Any]] = []
    timing: dict[tuple[str, int | None], float] = {}
    for language in ("ru", "en"):
        lang_pairs = [
            (row["doc_id"], row["cand_id"], row["candidate"], row["reference"])
            for row in pairs
            if row["lang"] == language and (row["doc_id"], row["cand_id"]) in by_key
        ]
        if not lang_pairs:
            continue
        # legacy
        start = time.monotonic()
        legacy_config = BertsConfig()
        results = compute_metrics(
            [item[2] for item in lang_pairs],
            [item[3] for item in lang_pairs],
            language,
            metrics=("bertscore",),
            berts_config=legacy_config,
            cache_dir=workdir / "berts-cache",
            per_pair=True,
        )
        raw_values = results["bertscore"]
        legacy_values = list(raw_values) if isinstance(raw_values, list) else [raw_values]
        for (doc_id, cand_id, _c, _r), f1 in zip(lang_pairs, legacy_values, strict=True):
            score_rows.append(
                {
                    "doc_id": doc_id,
                    "cand_id": cand_id,
                    "lang": language,
                    "variant": "legacy",
                    "layer": None,
                    "f1_raw": round(f1, 6),
                }
            )
        timing[("legacy", None)] = time.monotonic() - start
        print(
            f"phase scores: {language} legacy {len(legacy_values)} pairs "
            f"{timing[('legacy', None)]:.1f}s",
            flush=True,
        )
        # оконный энкодер: оба лимита, все слои за один проход
        for limit in (512, GTE_LIMIT):
            start = time.monotonic()
            for doc_id, cand_id, candidate, reference in lang_pairs:
                layered = windowed_gte_match_layers(
                    candidate, reference, gte_encoder, limit=limit
                )
                for layer in range(num_layers + 1):
                    _, _, f1 = layered[layer]
                    score_rows.append(
                        {
                            "doc_id": doc_id,
                            "cand_id": cand_id,
                            "lang": language,
                            "variant": f"{variant_prefix}-{limit}",
                            "layer": layer,
                            "f1_raw": round(f1, 6),
                        }
                    )
            elapsed = time.monotonic() - start
            timing[(f"{variant_prefix}-{limit}", None)] = elapsed
            for layer in range(num_layers + 1):
                timing[(f"{variant_prefix}-{limit}", layer)] = elapsed / (num_layers + 1)
            print(
                f"phase scores: {language} {variant_prefix}-{limit} all layers "
                f"{len(lang_pairs)} pairs {elapsed:.1f}s",
                flush=True,
            )

    # -- correlations with H_GLM ---------------------------------------------
    target: dict[tuple[str, str, str], float] = {}
    for (doc_id, cand_id), label_row in by_key.items():
        if label_row.get("h") is not None:
            target[(doc_id, cand_id, str(label_row["lang"]))] = float(label_row["h"])
    correlation_rows: list[dict[str, Any]] = []
    primary_rows: list[dict[str, Any]] = []
    length_by_pair = {
        (item["doc_id"], item["cand_id"]): item for item in length_rows
    }
    for score_row in score_rows:
        target_key = (score_row["doc_id"], score_row["cand_id"], score_row["lang"])
        if target_key not in target:
            continue
        length_row = length_by_pair[(score_row["doc_id"], score_row["cand_id"])]
        primary_rows.append(
            {
                **score_row,
                "h": target[target_key],
                "max_side": length_row["gte_max_side"],
                "bucket": length_row["bucket"],
            }
        )
    per_series: dict[tuple[str, str, int | None], list[dict[str, Any]]] = {}
    for row in primary_rows:
        per_series.setdefault((row["lang"], row["variant"], row["layer"]), []).append(row)
    for (series_lang, series_variant, series_layer), series_rows in sorted(
        per_series.items()
    ):
        correlation_rows.append(
            {
                "lang": series_lang,
                "variant": series_variant,
                "layer": series_layer,
                "n": len(series_rows),
                "pearson": pearson(
                    [series_row["f1_raw"] for series_row in series_rows],
                    [series_row["h"] for series_row in series_rows],
                ),
                "spearman": spearman(
                    [series_row["f1_raw"] for series_row in series_rows],
                    [series_row["h"] for series_row in series_rows],
                ),
            }
        )

    # -- корреляции по основной группе (513-8192) для выбора слоя (H9-D3) ----
    primary_correlation_rows: list[dict[str, Any]] = []
    for (series_lang, series_variant, series_layer), series_rows in sorted(
        per_series.items()
    ):
        bucket_rows = [
            row for row in series_rows if row.get("bucket") == "513-8192"
        ]
        if len(bucket_rows) >= 2:
            value = pearson(
                [row["f1_raw"] for row in bucket_rows],
                [row["h"] for row in bucket_rows],
            )
            primary_correlation_rows.append(
                {
                    "lang": series_lang,
                    "variant": series_variant,
                    "layer": series_layer,
                    "n": len(bucket_rows),
                    "pearson": value,
                    "spearman": spearman(
                        [row["f1_raw"] for row in bucket_rows],
                        [row["h"] for row in bucket_rows],
                    ),
                }
            )

    # -- within-document correlations (per variant, aggregated per language) --
    within: dict[tuple[str, str, int | None], list[float]] = {}
    for (series_lang, series_variant, series_layer), series_rows in sorted(
        per_series.items()
    ):
        by_doc: dict[str, list[dict[str, Any]]] = {}
        for series_row in series_rows:
            by_doc.setdefault(series_row["doc_id"], []).append(series_row)
        for doc_rows in by_doc.values():
            if len(doc_rows) >= 3:
                value = pearson(
                    [series_row["f1_raw"] for series_row in doc_rows],
                    [series_row["h"] for series_row in doc_rows],
                )
                if value is not None:
                    within.setdefault(
                        (series_lang, series_variant, series_layer), []
                    ).append(value)

    # -- relabel variability ---------------------------------------------------
    variability: dict[str, Any] = {}
    if args.relabel_judge:
        relabel_path = workdir / f"labels-{args.relabel_judge}.jsonl"
        if not relabel_path.exists():
            relabel_paths = sorted(workdir.glob(f"labels-{args.relabel_judge}-w*.jsonl"))
            relabeled: dict[tuple[str, str], dict[str, Any]] = {}
            for path in relabel_paths:
                for row in load_jsonl(path):
                    if row.get("status") == "ok":
                        relabeled[(row["doc_id"], row["cand_id"])] = row
        else:
            relabeled = {
                (row["doc_id"], row["cand_id"]): row
                for row in load_jsonl(relabel_path)
                if row.get("status") == "ok"
            }
            deltas: dict[str, list[float]] = {"s": [], "f": [], "h": []}
            for key, first in by_key.items():
                second = relabeled.get(key)
                if second is None:
                    continue
                for name in ("s", "f", "h"):
                    if first.get(name) is not None and second.get(name) is not None:
                        deltas[name].append(abs(float(first[name]) - float(second[name])))
            variability = {
                "pairs_relabeled": len(relabeled),
                "mean_abs_delta": {
                    name: (sum(values) / len(values)) if values else None
                    for name, values in deltas.items()
                },
            }
            print(f"phase relabel: {json.dumps(variability)}", flush=True)

    output = {
        "buckets_per_language": per_language,
        "score_pairs": len(score_rows),
        "correlations": correlation_rows,
        "primary_correlations": primary_correlation_rows,
        "within_doc_correlations_mean": {
            f"{lang}/{variant}/L{layer}": (
                sum(values) / len(values) if values else None
            )
            for (lang, variant, layer), values in sorted(within.items())
        },
        "relabel_variability": variability,
        "layer_choice": layer_choice(
            primary_correlation_rows, timing, f"{variant_prefix}-8192"
        ),
    }
    (workdir / f"analysis{tag}.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    with (workdir / f"analysis-rows{tag}.jsonl").open("w", encoding="utf-8") as handle:
        for row in primary_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        f"done: analysis{tag}.json + analysis-rows{tag}.jsonl "
        f"({len(primary_rows)} rows)",
        flush=True,
    )


if __name__ == "__main__":
    main()
