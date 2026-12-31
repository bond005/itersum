#!/usr/bin/env python3
"""H9-D6: оценить варианты весов (uniform/ref-idf/wiki-idf) на зафиксированном
протоколе — слой L1, лимит 8192 — на выборке и контрольной, по судьям.

F1 считается сырым (rescale не меняет корреляций); таблицы idf из
data/h9-idf/*.json. Вывод — корреляции Пирсона/Спирмена с H по языкам,
диапазонам и судьям.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from itersum.evaluation.gte import load_gte_encoder
from itersum.evaluation.windows import windowed_gte_match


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


def load_table(path: Path | None) -> dict[int, float] | None:
    if path is None or not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    table = data["table"]
    return {int(key): float(value) for key, value in table.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection-pairs", default="data/h9-selection/pairs.jsonl")
    parser.add_argument("--holdout-pairs", default="data/h9-holdout/pairs.jsonl")
    parser.add_argument("--idf-dir", default="data/h9-idf")
    parser.add_argument("--workdirs", default="reports/h9-selection,reports/h9-holdout")
    parser.add_argument("--layer", type=int, default=1)
    parser.add_argument("--limit", type=int, default=8192)
    args = parser.parse_args()

    encoder = load_gte_encoder(layer=args.layer)
    idf_dir = Path(args.idf_dir)
    weightings = {
        "uniform": None,
        "ref-idf": load_table(idf_dir / "ref-idf.json"),
        "wiki-idf-ru": load_table(idf_dir / "wiki-idf-ru.json"),
        "wiki-idf-en": load_table(idf_dir / "wiki-idf-en.json"),
    }
    import glob

    sets = [
        ("selection", Path(args.selection_pairs), "reports/h9-selection", ["glm-sel"]),
        ("holdout", Path(args.holdout_pairs), "reports/h9-holdout", ["glm-holdout", "mistral"]),
    ]
    for split, pairs_file, workdir, judges in sets:
        pairs = [
            json.loads(line)
            for line in pairs_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        labels: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
        for judge in judges:
            collected: dict[tuple[str, str], dict[str, Any]] = {}
            for path in glob.glob(f"{workdir}/labels-{judge}-w*.jsonl") or glob.glob(
                f"{workdir}/labels-{judge}.jsonl"
            ):
                with open(path, encoding="utf-8") as handle:
                    rows = [json.loads(line) for line in handle]
                for row in rows:
                    if row.get("status") == "ok":
                        collected[(row["doc_id"], row["cand_id"])] = row
            labels[judge] = collected
        print(f"\n=== {split} ===")
        for judge, label_map in labels.items():
            for weighting_name, table in weightings.items():
                series: dict[str, list[tuple[float, float]]] = {}
                for row in pairs:
                    label = label_map.get((row["doc_id"], row["cand_id"]))
                    if label is None or label.get("h") is None:
                        continue
                    if weighting_name.startswith("wiki-idf"):
                        table_for_lang = weightings[
                            f"wiki-idf-{row['lang']}"
                        ]
                        if not row["candidate"] or not row["reference"]:
                            continue
                        _, _, f1 = windowed_gte_match(
                            row["candidate"], row["reference"], encoder,
                            limit=args.limit, idf=table_for_lang,
                        )
                    else:
                        if not row["candidate"] or not row["reference"]:
                            continue
                        _, _, f1 = windowed_gte_match(
                            row["candidate"], row["reference"], encoder,
                            limit=args.limit, idf=table,
                        )
                    series.setdefault(row["lang"], []).append((f1, float(label["h"])))
                for lang, values in sorted(series.items()):
                    f1s = [value[0] for value in values]
                    hs = [value[1] for value in values]
                    r = pearson(f1s, hs)
                    print(
                        f"  {judge:10s} {weighting_name:10s} {lang}: n={len(values):5d} "
                        f"r={r and round(r, 3)} mean_f1={sum(f1s)/len(f1s):.3f} "
                        f"min_f1={min(f1s):.3f} max_f1={max(f1s):.3f}",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
