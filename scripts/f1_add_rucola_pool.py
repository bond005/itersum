"""F1-D21 diagnostic: add the RuCoLA pool with a stratified holdout.

RuCoLA (RussianNLP/rucola, Apache-2.0; Mikhailov et al., EMNLP 2022)
provides expert-annotated acceptability labels with an error taxonomy —
the sharpest grammar-training signal for the RU student, whose diagnosed
weakness is the inability to track the teacher's morphosyntactic axis.
The rows are scored by the same teacher (uniform labeling path) and their
probabilities are interpolated onto the corpus calibration curve (raw
teacher score -> published p), so the pool joins the grammar-only dataset
without re-fitting anything.

A stratified holdout (subset x acceptable, ~1k rows) is kept OUT of the
training pool: the student's discrimination on unseen RuCoLA rows decides
whether the ceiling is a data problem (fixable by data) or a feature-class
problem (F1-D21: contextual embeddings).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scorers"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pandas as pd
from train.label import bernoulli_labels, score_teacher  # noqa: E402

SUBSETS = ("in_domain_train.csv", "in_domain_dev.csv", "out_of_domain_dev.csv")


def load_subset(name: str) -> pd.DataFrame:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        repo_id="RussianNLP/rucola", filename=f"data/{name}", repo_type="dataset"
    )
    frame = pd.read_csv(path)
    frame["subset"] = {
        "in_domain_train.csv": "in_train",
        "in_domain_dev.csv": "in_dev",
        "out_of_domain_dev.csv": "ood_dev",
    }[name]
    frame["gold_acceptable"] = frame["acceptable"].astype(int)
    return frame


def load_corpus_map(records_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(raw teacher score, calibrated p) pairs of the current RU records."""
    grammar: list[float] = []
    calibrated: list[float] = []
    for line in records_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if "p_grammar" in row:
            grammar.append(float(row["p_grammar"]))
            calibrated.append(float(row["p"]))
    order = np.argsort(grammar, kind="mergesort")
    return np.asarray(grammar)[order], np.asarray(calibrated)[order]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--records", required=True, type=Path, help="current RU records (calibration curve)"
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--holdout-size", type=int, default=1000)
    parser.add_argument("--out-pool", required=True, type=Path)
    parser.add_argument("--out-holdout", required=True, type=Path)
    args = parser.parse_args()

    df = pd.concat((load_subset(name) for name in SUBSETS), ignore_index=True)
    df = df.drop_duplicates(subset="sentence")

    holdout_indices: list[int] = []
    for _, group in df.groupby(["subset", "gold_acceptable"], sort=False):
        take = max(1, round(args.holdout_size * len(group) / len(df)))
        sampled = group.sample(n=min(take, len(group)), random_state=args.seed)
        holdout_indices.extend(sampled.index.tolist())
    holdout = df.loc[sorted(set(holdout_indices))]
    pool = df.drop(index=holdout.index)
    print(f"rucola: pool {len(pool)} rows, holdout {len(holdout)} rows "
          f"(stratified subset x acceptable)", flush=True)

    all_sentences = df["sentence"].tolist()
    scores = score_teacher("grammar_ru", all_sentences, batch=args.batch, device=args.device)
    score_by_sentence = dict(zip(all_sentences, scores, strict=True))

    g_corpus, p_corpus = load_corpus_map(args.records)

    def calibrated(raw: float) -> float:
        return float(np.interp(raw, g_corpus, p_corpus))

    def rows_of(frame: pd.DataFrame) -> list[dict[str, object]]:
        out: list[dict[str, object]] = []
        for _, row in frame.iterrows():
            raw = score_by_sentence[str(row["sentence"])]
            out.append({
                "text": str(row["sentence"]),
                "p": calibrated(raw),
                "source": "rucola",
                "provenance": {
                    "model": "rucola",
                    "subset": str(row["subset"]),
                    "error_type": str(row["error_type"]),
                    "detailed_source": str(row["detailed_source"]),
                },
                "p_grammar": raw,
                "gold_acceptable": int(row["gold_acceptable"]),
            })
        return out

    pool_rows = rows_of(pool)
    pool_labels = bernoulli_labels([float(row["p"]) for row in pool_rows], seed=args.seed)
    for row, label in zip(pool_rows, pool_labels, strict=True):
        row["label"] = int(label)

    holdout_rows = rows_of(holdout)
    holdout_labels = bernoulli_labels([float(row["p"]) for row in holdout_rows], seed=args.seed)
    for row, label in zip(holdout_rows, holdout_labels, strict=True):
        row["label"] = int(label)

    args.out_pool.parent.mkdir(parents=True, exist_ok=True)
    for path, rows, gold in (
        (args.out_pool, pool_rows, False),
        (args.out_holdout, holdout_rows, True),
    ):
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                row_out = dict(row)
                if not gold:
                    row_out.pop("gold_acceptable")
                handle.write(json.dumps(row_out, ensure_ascii=False) + "\n")
    print(f"pool -> {args.out_pool} (share {sum(pool_labels) / len(pool_labels):.3f})", flush=True)
    print(f"holdout -> {args.out_holdout} ({len(holdout_rows)} rows, gold kept)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
