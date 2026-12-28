"""F1-D21 diagnostic: measure the student's discrimination on the RuCoLA holdout.

The holdout rows were never trained on. Metrics:
1. pair accuracy of the student (threshold 0.5) against the gold RuCoLA
   annotation and against the pipeline label (Bernoulli draw of the teacher
   probability);
2. Spearman rho of the student's score against the teacher's probability;
3. the same pair accuracy per error type (0 = no error; Syntax / Semantics /
   Morphology / Hallucination) — the paper's hardest classes;
4. mean teacher p and mean student p per class (calibration view).

Interpretation: good holdout discrimination with a bad F2 rho on our pools
means the ceiling is a data/domain problem; bad holdout discrimination too
means the feature class cannot express the signal (F1-D21 case).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scorers"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np


def rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--holdout", required=True, type=Path)
    parser.add_argument("--language", default="ru", choices=["ru", "en"])
    args = parser.parse_args()

    import importlib

    module = importlib.import_module(f"itersum_scorers_{args.language}")
    student = module.load(data_dir=args.model_dir)

    rows = [
        json.loads(line)
        for line in args.holdout.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    texts = [str(row["text"]) for row in rows]
    gold = np.array([int(row["gold_acceptable"]) for row in rows])
    teacher_p = np.array([float(row["p"]) for row in rows])
    pipeline_label = np.array([int(row["label"]) for row in rows])
    student_p = np.array(student.scores(texts))
    student_label = (student_p >= 0.5).astype(int)

    acc_gold = float((student_label == gold).mean())
    acc_pipeline = float((student_label == pipeline_label).mean())
    rho_teacher = rank_corr(student_p, teacher_p)
    print(f"holdout строк: {len(rows)}")
    print(f"pair accuracy vs GOLD RuCoLA:      {acc_gold:.4f}")
    print(f"pair accuracy vs pipeline label:   {acc_pipeline:.4f}")
    print(f"rho(student, teacher p):           {rho_teacher:.4f}")
    print(
        f"gold share: {float(gold.mean()):.3f} | "
        f"student share: {float(student_label.mean()):.3f}"
    )

    print("\nпо типам ошибок (gold 1 = без ошибки):")
    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[str(row["provenance"]["error_type"])].append(index)
    print(
        f"{'error_type':<14} {'n':>6} {'acc_gold':>9} "
        f"{'acc_pipe':>9} {'mean_tp':>8} {'mean_sp':>8}"
    )
    for error_type, indices in sorted(groups.items()):
        idx = np.array(indices)
        print(f"{error_type:<14} {len(idx):>6} "
              f"{float((student_label[idx] == gold[idx]).mean()):>9.4f} "
              f"{float((student_label[idx] == pipeline_label[idx]).mean()):>9.4f} "
              f"{float(teacher_p[idx].mean()):>8.4f} {float(student_p[idx].mean()):>8.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
