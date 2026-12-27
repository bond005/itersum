"""F1-D20a: quantile-map the RU grammar-only target to the EN operating range.

The RU teacher (RuCoLA) produces a high-centered raw probability distribution
(mean 0.788, median 0.858) that destabilizes distillation: the student's
validation loss degrades from the first epoch while the train loss falls
(+/-'0.08 gap by epoch 11). The EN teacher's target (mean 0.626) trains well.

The mapping is rank-preserving: each RU row's new probability is the
empirical quantile of the EN target distribution at the row's rank within
the RU distribution. The teacher's ranking is untouched, so every Spearman
comparison remains meaningful; only the operating point (and with it the
Bernoulli label balance) moves to the EN range.

Usage:
    python3 scripts/f1_recalibrate_target.py \
        --records data/f1-corpora/ru/ru.dataset_records.jsonl \
        --reference data/f1-corpora/en/en.dataset_records.jsonl \
        --seed 42 --out data/f1-corpora/ru/ru.dataset_records.d20cal.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scorers"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
from train.label import bernoulli_labels  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    def load(path: Path) -> list[dict[str, object]]:
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    records = load(args.records)
    reference = load(args.reference)
    ref_p = np.sort(np.asarray([float(row["p"]) for row in reference]))

    p = np.asarray([float(row["p"]) for row in records])
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p), dtype=float)
    # средние ранги на связках: одинаковые g получают одинаковую новую p
    index = 0
    sorted_p = p[order]
    while index < len(sorted_p):
        end = index
        while end + 1 < len(sorted_p) and sorted_p[end + 1] == sorted_p[index]:
            end += 1
        average_rank = (index + end) / 2.0
        ranks[order[index : end + 1]] = average_rank
        index = end + 1
    quantile_positions = (ranks + 0.5) / len(p)
    new_p = np.quantile(ref_p, quantile_positions)

    labels = bernoulli_labels(list(new_p), seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for row, probability, label in zip(records, new_p, labels, strict=True):
            row["p"] = round(float(probability), 6)
            row["label"] = int(label)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        f"quantile-mapped {len(records)} records: "
        f"p mean {float(new_p.mean()):.4f} (было {float(p.mean()):.4f}), "
        f"positive share {sum(labels) / len(labels):.4f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
