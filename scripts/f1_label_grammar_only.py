"""F1-D20: grammar-only relabel of the sentence-source records.

Builds the grammar-only records for sentence sources (wikipedia, llm_summaries,
synthetic) by joining the stored teacher grammar scores (`p_grammar` column of
the full labeling outputs) onto the current dataset records; summary pools are
relabeled separately by `f1_label_summaries.py --signal grammar`.

Usage:
    python scripts/f1_label_grammar_only.py --language ru \
        --records data/f1-corpora/ru/ru.dataset_records.jsonl \
        --components data/f1-corpora/ru/ru.labels.jsonl \
        --seed 42 --out data/f1-corpora/ru/ru.grammar_only.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scorers"))

from train.label import build_grammar_only_records  # noqa: E402


def load_components(path: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if "p_grammar" not in row:
                continue
            out.setdefault(str(row["text"]), float(row["p_grammar"]))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", required=True, choices=["ru", "en"])
    parser.add_argument("--records", required=True, type=Path)
    parser.add_argument("--components", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    records = [
        json.loads(line)
        for line in args.records.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    components = load_components(args.components)
    out = build_grammar_only_records(records, components, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for row in out:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        f"{args.language}: {len(out)} grammar-only records "
        f"(seed {args.seed}) -> {args.out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
