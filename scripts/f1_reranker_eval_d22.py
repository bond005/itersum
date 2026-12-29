"""F1-D22 evaluation: the pairwise reranker student on the D22 criteria.

1. RuCoLA holdout (the money shot): pairs (gold-acceptable, gold-error)
   with known direction; pair accuracy per error type — hashembed scored
   0-12% error detection there.
2. BT-anchored F2: Bradley-Terry scores fitted from pairwise outcomes on
   the test split -> Spearman rho against the teacher p (per language).
3. Candidate tournaments (F1-D19 adaptation): K=4 groups of test
   summaries ranked by pairwise round-robin; top-1 agreement with the
   teacher argmax and worst-pick on spread groups.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scorers"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

INSTRUCTIONS = {
    "ru": "Какой из двух текстов грамматически лучше?",
    "en": "Which of the two texts is grammatically better?",
}


def load_jsonl(path: Path) -> list[dict[str, object]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


class Scorer:
    def __init__(
        self,
        model_dir: Path,
        batch_size: int = 64,
        max_length: int = 1024,
        trust_remote_code: bool = False,
    ):
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_dir, trust_remote_code=trust_remote_code
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_dir, trust_remote_code=trust_remote_code
        ).to(dtype=torch.float32).cuda()
        self.model.eval()
        self.batch_size = batch_size
        self.max_length = max_length

    def score_pairs(self, pairs: list[tuple[str, str, str]]) -> np.ndarray:
        """Логиты для троек (instruction, text_a, text_b): >0 значит B лучше A."""
        logits: list[float] = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for start in range(0, len(pairs), self.batch_size):
                chunk = pairs[start : start + self.batch_size]
                texts_a = [f"{instruction} {text_a}" for instruction, text_a, _ in chunk]
                texts_b = [text_b for _, _, text_b in chunk]
                batch = self.tokenizer(
                    texts_a,
                    text_pair=texts_b,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to("cuda")
                out = self.model(**batch).logits.view(-1).float().cpu().numpy()
                logits.extend(float(value) for value in out)
        return np.asarray(logits)


def rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def rucola_holdout(scorer: Scorer, holdout_path: Path, seed: int) -> None:
    rows = load_jsonl(holdout_path)
    good = [row for row in rows if int(row["gold_acceptable"]) == 1]
    bad = [row for row in rows if int(row["gold_acceptable"]) == 0]
    rng = np.random.default_rng(seed)
    pairs = []
    meta = []
    for row_bad in bad:
        row_good = good[int(rng.integers(0, len(good)))]
        # (A=good, B=bad): логит должен быть < 0 (B хуже)
        pairs.append((INSTRUCTIONS["ru"], str(row_good["text"]), str(row_bad["text"])))
        meta.append(str(row_bad["provenance"]["error_type"]))
    logits = scorer.score_pairs(pairs)
    correct = (logits < 0).astype(int)
    print("\n=== RuCoLA holdout (парная точность; A=gold-good, B=gold-error, logit<0 верно):")
    print(f"всего пар: {len(pairs)} | acc: {float(correct.mean()):.4f}")
    by_type: dict[str, list[int]] = defaultdict(list)
    for index, error_type in enumerate(meta):
        by_type[error_type].append(index)
    print(f"{'error_type':<14} {'n':>5} {'acc':>7} {'mean_logit':>11}")
    for error_type, indices in sorted(by_type.items()):
        idx = np.array(indices)
        print(f"{error_type:<14} {len(idx):>5} {float(correct[idx].mean()):>7.4f} "
              f"{float(logits[idx].mean()):>11.3f}")


def bt_scores(
    scorer: Scorer,
    records: list[dict[str, object]],
    language: str,
    pairs_n: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    texts = [str(row["text"]) for row in records]
    teacher_p = np.asarray([float(row["p"]) for row in records])
    rng = np.random.default_rng(seed)
    left = rng.integers(0, len(records), size=pairs_n)
    right = rng.integers(0, len(records), size=pairs_n)
    keep = left != right
    left, right = left[keep], right[keep]
    pairs = [
        (INSTRUCTIONS[language], texts[int(i)], texts[int(j)])
        for i, j in zip(left, right, strict=True)
    ]
    logits = scorer.score_pairs(pairs)
    # Bradley-Terry (простая оценка): s_i = log((wins_i + 0.5) / (games_i - wins_i + 0.5))
    wins = np.zeros(len(records))
    games = np.zeros(len(records))
    for value, i, j in zip(logits, left, right, strict=True):
        games[int(i)] += 1
        games[int(j)] += 1
        # logit > 0 ⇔ B лучше A (конвенция обучения) — победитель B
        if value > 0:
            wins[int(j)] += 1
        else:
            wins[int(i)] += 1
    s = np.log((wins + 0.5) / (games - wins + 0.5))
    rho = float(np.corrcoef(np.argsort(np.argsort(s)), np.argsort(np.argsort(teacher_p)))[0, 1])
    return s, teacher_p, rho


def tournaments(
    scorer: Scorer,
    records: list[dict[str, object]],
    language: str,
    trials: int,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    summaries = [row for row in records if row.get("source") == "summaries"]
    instruction = INSTRUCTIONS[language]
    top1 = 0
    worst = 0
    spread_groups = 0
    for _ in range(trials):
        idx = rng.choice(len(summaries), size=4, replace=False)
        group = [summaries[int(i)] for i in idx]
        teacher_p = np.asarray([float(row["p"]) for row in group])
        pairs = [(instruction, str(row["text"]), str(group[j]["text"]))
                 for i, row in enumerate(group) for j in range(4) if i < j]
        logits = scorer.score_pairs(pairs)
        wins = np.zeros(4)
        k = 0
        for i in range(4):
            for j in range(4):
                if i < j:
                    if logits[k] < 0:  # B хуже -> победа A
                        wins[i] += 1
                    else:
                        wins[j] += 1
                    k += 1
        pick = int(np.argmax(wins))
        if pick == int(np.argmax(teacher_p)):
            top1 += 1
        if float(teacher_p.max() - teacher_p.min()) >= 0.3:
            spread_groups += 1
            if pick == int(np.argmin(teacher_p)):
                worst += 1
    print(f"\n=== Турниры кандидатов {language} (K=4, {trials} групп):")
    print(f"top-1 совпал с учителем: {top1 / trials:.4f}")
    if spread_groups:
        print(
            f"выбор худшего при разбросе>=0.3: {worst / spread_groups:.4f} "
            f"({spread_groups} групп)"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--language", required=True, choices=["ru", "en"])
    parser.add_argument("--records", required=True, type=Path)
    parser.add_argument("--holdout", type=Path, default=None, help="RuCoLA holdout (RU only)")
    parser.add_argument("--bt-pairs", type=int, default=30000)
    parser.add_argument("--tournaments", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="needed for checkpoints trained from the pre-native revision "
        "(model_type 'new' with auto_map) and for transformers < 5.18",
    )
    args = parser.parse_args()

    scorer = Scorer(args.model_dir, trust_remote_code=args.trust_remote_code)
    records = load_jsonl(args.records)
    test = [row for row in records if row.get("split") == "test"]
    print(f"{args.language}: test {len(test)} строк")

    if args.holdout is not None and args.language == "ru":
        rucola_holdout(scorer, args.holdout, args.seed)

    s, teacher_p, rho = bt_scores(scorer, test, args.language, args.bt_pairs, args.seed + 1)
    print(f"\n=== BT-анкерный F2 ({args.language}):")
    print(f"rho(BT-скор, p учителя) = {rho:.4f}")

    tournaments(scorer, test, args.language, args.tournaments, args.seed + 2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
