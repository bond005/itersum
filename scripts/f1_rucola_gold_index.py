"""F1-D22: gold index for the rucola pool rows (stratification data prep).

The D21 pool build dropped ``gold_acceptable`` from the pool rows (a
provenance-contract gap), which made stratified pair sampling impossible.
This script restores the gold labels by joining the pool texts against the
RuCoLA CSVs and writes a compact index consumed by the streaming trainer.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scorers"))

SUBSETS = ("in_domain_train.csv", "in_domain_dev.csv", "out_of_domain_dev.csv")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", required=True, type=Path, help="rucola_pool.jsonl")
    parser.add_argument("--holdout", required=True, type=Path, help="rucola_holdout.jsonl")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    import pandas as pd
    from huggingface_hub import hf_hub_download

    gold_by_text: dict[str, int] = {}
    for name in SUBSETS:
        path = hf_hub_download(
            repo_id="RussianNLP/rucola", filename=f"data/{name}", repo_type="dataset"
        )
        frame = pd.read_csv(path)
        for sentence, acceptable in zip(frame["sentence"], frame["acceptable"], strict=True):
            gold_by_text.setdefault(str(sentence), int(acceptable))

    pool_rows = [
        json.loads(line)
        for line in args.pool.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    holdout_texts = {
        str(json.loads(line)["text"])
        for line in args.holdout.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }

    missing = [row["text"] for row in pool_rows if str(row["text"]) not in gold_by_text]
    if missing:
        raise SystemExit(
            f"gold не найден для {len(missing)} строк пула, "
            f"например {missing[0][:60]!r}"
        )
    overlap = [str(row["text"]) for row in pool_rows if str(row["text"]) in holdout_texts]
    if overlap:
        raise SystemExit(f"ПЕРЕСЕЧЕНИЕ пула и holdout: {len(overlap)} строк!")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    gold_values = []
    with args.out.open("w", encoding="utf-8") as handle:
        for row in pool_rows:
            gold = gold_by_text[str(row["text"])]
            gold_values.append(gold)
            handle.write(
                json.dumps({"text": row["text"], "gold": gold}, ensure_ascii=False) + "\n"
            )
    print(
        f"gold-индекс: {len(gold_values)} строк пула | доля gold-1 "
        f"{sum(gold_values) / len(gold_values):.3f} | holdout чист -> {args.out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
