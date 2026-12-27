"""F1-D15: доли позитивных по бинам длины для пулов саммари (планирование смеси).

Верификатор датасета держит долю позитивных в каждом бине длины (≥100 строк)
в [0.25, 0.75]. Скрипт печатает по каждому пулу саммари и по предложенной
смеси (веса пулов + соотношение предложений) ожидаемые составы бинов — так
смесь подбирается до сборки, а не перебором сборок.

Usage:
    python scripts/f1_pool_shares.py \
        --labels data/f1-corpora/en/en.summary_labels_meno_tiny.jsonl=1.0 \
        --labels data/f1-corpora/en/en.summary_labels_ruadapt.jsonl=1.0 \
        --sentence-labels data/f1-corpora/en/en.balanced.labels.jsonl \
        --sentence-ratio 0.5
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

LENGTH_BINS: tuple[tuple[int, int], ...] = (
    (3, 4), (5, 6), (7, 9), (10, 14), (15, 21), (22, 30), (31, 45), (46, 60),
    (61, 100), (101, 200), (201, 400), (401, 1000),
    (1001, 2000), (2001, 100000),
)


def bin_of(words: int) -> int | None:
    for index, (low, high) in enumerate(LENGTH_BINS):
        if low <= words <= high:
            return index
    return None


def load_pool(path: Path) -> list[tuple[int, int]]:
    """→ список (бин, метка) для записей пула; строки без бина пропускаются."""
    rows: list[tuple[int, int]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            words = len(str(record.get("text", "")).split())
            index = bin_of(words)
            if index is None:
                continue
            rows.append((index, int(record["label"])))
    return rows


def bin_stats(rows: list[tuple[int, int]]) -> dict[int, tuple[int, float]]:
    counts: dict[int, list[int]] = {}
    for index, label in rows:
        counts.setdefault(index, [0, 0])
        counts[index][0] += 1
        counts[index][1] += label
    return {
        index: (total, positives / total)
        for index, (total, positives) in counts.items()
        if total
    }


def fmt(stats: dict[int, tuple[int, float]]) -> str:
    cells = []
    for index, (_low, high) in enumerate(LENGTH_BINS):
        total, share = stats.get(index, (0, 0.0))
        # гейт верификатора — только бины ≤60 слов (для предложений);
        # для наглядности помечаем и их
        mark = "!" if total >= 100 and high <= 60 and not 0.25 <= share <= 0.75 else " "
        cells.append(f"{total:>5}/{share:4.2f}{mark}" if total else "    -      ")
    return " ".join(cells)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--labels",
        nargs="+",
        required=True,
        help="пулы в виде путь[=вес], вес по умолчанию 1.0",
    )
    parser.add_argument("--sentence-labels", type=Path, default=None)
    parser.add_argument("--sentence-ratio", type=float, default=0.5)
    args = parser.parse_args()

    pools: list[tuple[str, float, list[tuple[int, int]]]] = []
    for spec in args.labels:
        path, _, weight = spec.partition("=")
        pools.append((Path(path).name, float(weight) if weight else 1.0, load_pool(Path(path))))

    header = "бин слов      " + " ".join(f"{low}-{high:<13}" for low, high in LENGTH_BINS)
    print(header)
    total_summary_rows = 0
    for name, weight, rows in pools:
        stats = bin_stats(rows)
        global_share = sum(label for _, label in rows) / len(rows)
        print(f"{name:<14} n={len(rows)} w={weight:g} глоб.={global_share:.3f}")
        print("  " + fmt({k: (round(v[0] * weight), v[1]) for k, v in stats.items()}))
        total_summary_rows += round(len(rows) * weight)

    sentence_rows: list[tuple[int, int]] | None = None
    if args.sentence_labels:
        sentence_rows = load_pool(args.sentence_labels)
        target = round(args.sentence_ratio * total_summary_rows)
        print(
            f"{'sentences':<14} n={len(sentence_rows)} → {target} "
            f"(ratio {args.sentence_ratio:g})"
        )
        sentence_stats = bin_stats(sentence_rows)
        scale = target / len(sentence_rows) if sentence_rows else 0.0
        print("  " + fmt({k: (round(v[0] * scale), v[1]) for k, v in sentence_stats.items()}))

    # проекция смеси: счётчики масштабируются линейно, доли сохраняются
    mix: dict[int, list[float]] = {}
    for _, weight, rows in pools:
        for index, label in rows:
            bucket = mix.setdefault(index, [0.0, 0.0])
            bucket[0] += weight
            bucket[1] += float(label)
    if sentence_rows:
        scale = (args.sentence_ratio * total_summary_rows) / len(sentence_rows)
        for index, label in sentence_rows:
            bucket = mix.setdefault(index, [0.0, 0.0])
            bucket[0] += scale
            bucket[1] += float(label) * scale
    print(f"{'MIX':<14} Σ={sum(v[0] for v in mix.values()):.0f} "
          f"глоб.={sum(v[1] for v in mix.values()) / max(1, sum(v[0] for v in mix.values())):.3f}")
    print("  " + fmt({k: (round(v[0]), v[1] / v[0]) for k, v in mix.items() if v[0] > 0}))
    return 0


if __name__ == "__main__":
    main()
