"""E8-D2: standalone F1-RadGraph scoring over saved harness samples.

Запускается в med-env (transformers 4.49 + radgraph 0.1.18): radgraph
несовместим с transformers 5.x основного окружения, поэтому F1-RadGraph
исключён из локальной задачи и считается здесь по сохранённым выборкам.

Usage (med-env):
    python scripts/score_radgraph.py --samples reports/med/mimic_repsum_local/samples.json \\
        --out reports/med/radgraph.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def load_pairs(samples: Path) -> list[tuple[str, str]]:
    """Пары (предсказание, эталон) из выборок harness (E8-D2)."""
    data = json.loads(samples.read_text(encoding="utf-8"))
    pairs: list[tuple[str, str]] = []
    for task_rows in data.values():
        if not isinstance(task_rows, list):
            continue
        for sample in task_rows:
            target = sample.get("target")
            reference = target[0] if isinstance(target, (list, tuple)) and target else target
            responses = sample.get("resps") or []
            if not responses or not responses[0] or not reference:
                continue
            prediction = str(responses[0][0])
            pairs.append((prediction, str(reference)))
    return pairs


def score_radgraph(pairs: list[tuple[str, str]]) -> tuple[float, int]:
    """Средний F1-RadGraph по парам (E8-D2); пустой ввод — (nan, 0)."""
    if not pairs:
        return float("nan"), 0
    from radgraph import F1RadGraph  # type: ignore[import-untyped]

    scorer = F1RadGraph(reward_level="partial")
    predictions = [prediction for prediction, _ in pairs]
    references = [reference for _, reference in pairs]
    scores, _, _, _ = scorer(hyps=predictions, refs=references)
    finite = [float(score) for score in scores if np.isfinite(score)]
    mean = float(np.mean(finite)) if finite else float("nan")
    return mean, len(finite)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", required=True, help="harness samples.json")
    parser.add_argument("--out", required=True, help="output JSON")
    args = parser.parse_args()
    pairs = load_pairs(Path(args.samples))
    mean, counted = score_radgraph(pairs)
    payload = {
        "f1_radgraph": None if not np.isfinite(mean) else mean,
        "scored_pairs": counted,
        "total_pairs": len(pairs),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"pairs: {counted}/{len(pairs)}, f1_radgraph: {mean:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
