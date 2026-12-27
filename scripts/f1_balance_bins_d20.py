"""F1-D20: per-bin majority-class trim for the grammar-only records.

The F1-D10 balancing mechanism applied to the new labels: within sentence
word-count bins (≤ 60 words, ≥ 100 rows, train split) whose positive share
exceeds the BIN_WINDOW edge (0.75), positive rows are removed until the bin
share returns to the window edge. Removal is deterministic (sha256 of the
text), touches only sentence-source rows and never relabels anything;
summary rows are kept natural (their composition is guarded by the
source-band gate).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

BIN_EDGES = (1, 3, 5, 7, 10, 15, 22, 31, 46, 61, 101, 201, 401, 1001, 2001)


def bin_of(words: int) -> int | None:
    for index in range(len(BIN_EDGES) - 1):
        if BIN_EDGES[index] <= words < BIN_EDGES[index + 1]:
            return index
    return None


def words_of(text: str) -> int:
    return len(text.split())


def trim_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--window-high", type=float, default=0.75)
    parser.add_argument("--target", type=float, default=0.74)
    parser.add_argument("--min-bin-rows", type=int, default=100)
    parser.add_argument(
        "--exclude-source",
        nargs="*",
        default=[],
        help="sources whose rows are never removed (their share is intrinsic)",
    )
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in args.records.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    excluded = set(args.exclude_source)
    bins: dict[int, list[int]] = {}
    for index, row in enumerate(rows):
        if row.get("source") == "summaries" or row.get("split") != "train":
            continue
        if str(row.get("source")) in excluded:
            continue
        words = words_of(str(row["text"]))
        bin_index = bin_of(words)
        if bin_index is None or words >= 61:
            continue
        bins.setdefault(bin_index, []).append(index)

    drop: set[int] = set()
    for bin_index in sorted(bins):
        indices = bins[bin_index]
        size = len(indices)
        if size < args.min_bin_rows:
            continue
        positives = [index for index in indices if int(rows[index]["label"]) == 1]
        share = len(positives) / size
        if share <= args.window_high + 1e-9:
            continue
        # Удаление позитива уменьшает и числитель, и знаменатель, поэтому
        # счёт идёт из уравнения (P − x)/(N − x) = t:  x = (P − t·N)/(1 − t).
        target = args.target
        excess = int((len(positives) - target * size) / (1.0 - target)) + 1
        excess = min(excess, len(positives))
        positives.sort(key=lambda index: trim_key(str(rows[index]["text"])))
        drop.update(positives[:excess])
        low, high = BIN_EDGES[bin_index], BIN_EDGES[bin_index + 1]
        print(
            f"bin {low}-{high}: share {share:.3f} -> trim {excess} positives "
            f"({size} rows)",
            flush=True,
        )

    kept = [row for index, row in enumerate(rows) if index not in drop]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for row in kept:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"removed {len(drop)} rows total -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
