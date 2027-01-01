#!/usr/bin/env python3
"""H9-D8 (v3): анализ — свип слоёв GTE и BGE-M3, корреляция с Q.

Читает пары v3 и метки Mistral; считает сырой F1 для всех слоёв GTE и
BGE-M3 (оба лимита) и легаси; корреляция Пирсона/Спирмена с Q (SimpleCriteria).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

from itersum.evaluation.gte import BGE_NUM_LAYERS, load_bge_encoder, load_gte_encoder
from itersum.evaluation.metrics import compute_metrics
from itersum.evaluation.windows import GTE_NUM_LAYERS, windowed_gte_match_layers


def pearson(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 2:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx == 0 or vy == 0:
        return None
    return cov / math.sqrt(vx * vy)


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


def load_labels(workdir: Path, judge: str) -> dict[tuple[str, str], dict[str, Any]]:
    result: dict[tuple[str, str], dict[str, Any]] = {}
    direct = workdir / f"labels-{judge}.jsonl"
    paths = (
        [direct]
        if direct.exists()
        else sorted(workdir.glob(f"labels-{judge}-w*.jsonl"))
    )
    for path in paths:
        for row in (
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ):
            result[(row["doc_id"], row["cand_id"])] = row
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--judge", default="mistral")
    parser.add_argument(
        "--encoders",
        default="gte,bge-m3,legacy",
        help="список энкодеров через запятую",
    )
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    tag = f"-{args.tag}" if args.tag else ""

    workdir = Path(args.workdir)
    pairs = [
        json.loads(line)
        for line in Path(args.pairs).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    labels = load_labels(workdir, args.judge)
    by_key = {
        (row["doc_id"], row["cand_id"]): row
        for row in labels.values()
        if row.get("status") == "ok"
    }
    print(f"pairs: {len(pairs)}, labels ok: {len(by_key)}", flush=True)

    encoders = args.encoders.split(",")

    # -- GTE и BGE-M3 свип ------------------------------------------------------
    for encoder_name in encoders:
        if encoder_name == "legacy":
            continue
        print(f"\n=== {encoder_name} ===", flush=True)
        if encoder_name == "bge-m3":
            encoder = load_bge_encoder(layer=0)
            num_layers = BGE_NUM_LAYERS
        else:
            encoder = load_gte_encoder(layer=0)
            num_layers = GTE_NUM_LAYERS
        variant_prefix = "bge" if encoder_name == "bge-m3" else "gte"

        score_rows: list[dict[str, Any]] = []
        timing: dict[tuple[str, int | None], float] = {}
        for lang in ("ru", "en"):
            lang_pairs = [
                row
                for row in pairs
                if row["lang"] == lang and (row["doc_id"], row["cand_id"]) in by_key
            ]
            if not lang_pairs:
                continue
            for limit in (512, 8192):
                start = time.monotonic()
                for row in lang_pairs:
                    layered = windowed_gte_match_layers(
                        row["candidate"], row["reference"], encoder, limit=limit
                    )
                    for layer in range(num_layers + 1):
                        _, _, f1 = layered[layer]
                        score_rows.append(
                            {
                                "doc_id": row["doc_id"],
                                "cand_id": row["cand_id"],
                                "lang": lang,
                                "domain": row.get("domain", ""),
                                "split": row.get("split", ""),
                                "variant": f"{variant_prefix}-{limit}",
                                "layer": layer,
                                "f1_raw": round(f1, 6),
                            }
                        )
                elapsed = time.monotonic() - start
                timing[(f"{variant_prefix}-{limit}", None)] = elapsed
                print(
                    f"  {lang} {variant_prefix}-{limit} all layers "
                    f"{len(lang_pairs)} pairs {elapsed:.1f}s",
                    flush=True,
                )

        # -- корреляции с Q ----------------------------------------------------
        correlation_rows: list[dict[str, Any]] = []
        target: dict[tuple[str, str], float] = {}
        for (doc_id, cand_id), row in by_key.items():
            if row.get("q") is not None:
                target[(doc_id, cand_id)] = float(row["q"])

        # собрать (f1, q) по (domain, lang, variant, layer, split)
        keyed: dict[Any, list[tuple[float, float]]] = {}
        for row in score_rows:
            key_pair = (row["doc_id"], row["cand_id"])
            if key_pair not in target:
                continue
            key = (
                row["domain"],
                row["lang"],
                row["variant"],
                row["layer"],
                row["split"],
            )
            keyed.setdefault(key, []).append((row["f1_raw"], target[key_pair]))

        for key in sorted(keyed):
            values = keyed[key]
            f1s = [v[0] for v in values]
            qs = [v[1] for v in values]
            correlation_rows.append(
                {
                    "domain": key[0],
                    "lang": key[1],
                    "variant": key[2],
                    "layer": key[3],
                    "split": key[4],
                    "n": len(values),
                    "pearson": pearson(f1s, qs),
                    "spearman": spearman(f1s, qs),
                    "mean_f1": round(sum(f1s) / len(f1s), 3),
                    "min_f1": round(min(f1s), 3),
                    "max_f1": round(max(f1s), 3),
                }
            )

        output = {
            "encoder": encoder_name,
            "num_layers": num_layers,
            "correlations": correlation_rows,
            "timing": {str(k): round(v, 1) for k, v in timing.items()},
        }
        output_path = workdir / f"analysis-{encoder_name}{tag}.json"
        output_path.write_text(
            json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        print(f"  wrote {output_path} ({len(correlation_rows)} rows)", flush=True)

    # -- Легаси --------------------------------------------------------------
    if "legacy" in encoders:
        print("\n=== legacy ===", flush=True)
        score_rows_legacy: list[dict[str, Any]] = []
        for lang in ("ru", "en"):
            lang_pairs = [
                row
                for row in pairs
                if row["lang"] == lang and (row["doc_id"], row["cand_id"]) in by_key
            ]
            if not lang_pairs:
                continue
            start = time.monotonic()
            results = compute_metrics(
                [r["candidate"] for r in lang_pairs],
                [r["reference"] for r in lang_pairs],
                lang,
                metrics=("bertscore",),
                cache_dir=workdir / "berts-cache",
                per_pair=True,
            )
            raw = results["bertscore"]
            legacy_values: list[float] = (
                list(raw) if isinstance(raw, list) else [float(raw)]
            )
            for row, f1 in zip(lang_pairs, legacy_values, strict=True):
                score_rows_legacy.append(
                    {
                        "doc_id": row["doc_id"],
                        "cand_id": row["cand_id"],
                        "lang": lang,
                        "domain": row.get("domain", ""),
                        "split": row.get("split", ""),
                        "variant": "legacy",
                        "layer": None,
                        "f1_raw": round(f1, 6),
                    }
                )
            print(
                f"  {lang} legacy {len(lang_pairs)} pairs "
                f"{time.monotonic() - start:.1f}s",
                flush=True,
            )

        target = {}
        for (doc_id, cand_id), row in by_key.items():
            if row.get("q") is not None:
                target[(doc_id, cand_id)] = float(row["q"])

        legacy_keyed: dict[Any, list[tuple[float, float]]] = {}
        for row in score_rows_legacy:
            key_pair = (row["doc_id"], row["cand_id"])
            if key_pair not in target:
                continue
            key = (row["domain"], row["lang"], "legacy", None, row["split"])
            legacy_keyed.setdefault(key, []).append((row["f1_raw"], target[key_pair]))

        correlation_rows_legacy = []
        for key in sorted(legacy_keyed):
            values = legacy_keyed[key]
            f1s = [v[0] for v in values]
            qs = [v[1] for v in values]
            correlation_rows_legacy.append(
                {
                    "domain": key[0],
                    "lang": key[1],
                    "variant": "legacy",
                    "layer": None,
                    "split": key[4],
                    "n": len(values),
                    "pearson": pearson(f1s, qs),
                    "spearman": spearman(f1s, qs),
                    "mean_f1": round(sum(f1s) / len(f1s), 3),
                    "min_f1": round(min(f1s), 3),
                    "max_f1": round(max(f1s), 3),
                }
            )

        output = {
            "encoder": "legacy",
            "correlations": correlation_rows_legacy,
        }
        output_path = workdir / f"analysis-legacy{tag}.json"
        output_path.write_text(
            json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        print(f"  wrote {output_path} ({len(correlation_rows_legacy)} rows)", flush=True)

    print("\ndone", flush=True)


if __name__ == "__main__":
    main()
