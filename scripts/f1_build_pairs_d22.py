"""F1-D22: build the pairwise preference dataset for the reranker student.

Pairs are sampled within a language from the grammar-only records: the
direction follows the teacher's mean-based grammar score (monotone in any
calibration), and near-ties soften through the temperature
`P(B≻A) = σ((p_B − p_A)/T)`. Both orders are written (symmetry
augmentation). A held-out validation slice is carved out per language.

The language-matched instruction goes into the query slot of the reranker
(the criterion), the first summary is appended to it, the second summary
takes the passage slot: `logit > 0 ⇔ B is more acceptable than A`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

INSTRUCTIONS = {
    "ru": "Какое из двух резюме грамматически лучше?",
    "en": "Which of the two summaries is grammatically better?",
}


def load_texts(path: Path) -> list[dict[str, object]]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    seen: set[str] = set()
    out: list[dict[str, object]] = []
    for row in rows:
        text = str(row["text"])
        if text in seen:
            continue
        seen.add(text)
        out.append({"text": text, "p": float(row["p"])})
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True, nargs="+", type=Path)
    parser.add_argument("--pairs-per-language", type=int, default=60000)
    parser.add_argument("--temperature", type=float, default=0.15)
    parser.add_argument("--val-frac", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-train", required=True, type=Path)
    parser.add_argument("--out-val", required=True, type=Path)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    train_rows: list[dict[str, object]] = []
    val_rows: list[dict[str, object]] = []
    stats: dict[str, tuple[int, int]] = {}

    for records_path in args.records:
        language = records_path.stem.split(".")[0]
        if language not in INSTRUCTIONS:
            raise SystemExit(f"cannot infer language from {records_path.name}")
        rows = load_texts(records_path)
        n_pairs = args.pairs_per_language
        left = rng.integers(0, len(rows), size=n_pairs)
        right = rng.integers(0, len(rows), size=n_pairs)
        keep = left != right
        left, right = left[keep], right[keep]

        examples: list[dict[str, object]] = []
        for index_a, index_b in zip(left, right, strict=True):
            row_a, row_b = rows[int(index_a)], rows[int(index_b)]
            target = float(
                1.0
                / (1.0 + np.exp(-(row_b["p"] - row_a["p"]) / args.temperature))
            )
            instruction = INSTRUCTIONS[language]
            for text_a, text_b, flipped in (
                (row_a["text"], row_b["text"], False),
                (row_b["text"], row_a["text"], True),
            ):
                examples.append({
                    "language": language,
                    "instruction": instruction,
                    "text_a": text_a,
                    "text_b": text_b,
                    # цель для порядка (A, B): P(B лучше A)
                    "target": 1.0 - target if flipped else target,
                })
        cutoff = int(len(examples) * (1.0 - args.val_frac))
        perm = rng.permutation(len(examples))
        val_rows.extend(examples[index] for index in perm[cutoff:])
        train_rows.extend(examples[index] for index in perm[:cutoff])
        stats[language] = (len(rows), len(examples))

    args.out_train.parent.mkdir(parents=True, exist_ok=True)
    for path, rows in ((args.out_train, train_rows), (args.out_val, val_rows)):
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    for language, (n_texts, n_examples) in stats.items():
        print(f"{language}: {n_texts} текстов -> {n_examples} пар-примеров", flush=True)
    print(
        f"train {len(train_rows)} | val {len(val_rows)} -> "
        f"{args.out_train.name}, {args.out_val.name}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
