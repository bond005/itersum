"""F1-D9: train a text-quality student from the bond005/accept dataset (CLI).

Loads the public dataset with the pinned revision via Hugging Face Datasets,
trains the textcat CNN on the dataset's own train split, fits the isotonic
calibration on validation and writes model/, calibration.json, metadata.json.
Seeds random/numpy with the training seed before training so the weights are
byte-reproducible (the F1-D9 determinism gate; the smoke run must be repeated
twice and yield identical hashes).

Usage:
    python scripts/f1_train.py --language ru \\
        --labels data/f1-corpora/ru/ru.balanced.labels.jsonl \\
        --out-dir artifacts/ru
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np  # venv обучения

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scorers"))

from train.train import TrainingConfig, limit_records, load_dataset_records, train_student  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", required=True, choices=["ru", "en"])
    parser.add_argument(
        "--labels",
        required=True,
        help="local balanced labels JSONL (provenance hash; not the training input)",
    )
    parser.add_argument("--out-dir", required=True, help="where to write the artifacts")
    parser.add_argument("--revision", default=None, help="pinned bond005/accept revision")
    parser.add_argument("--label-seed", type=int, default=42)
    parser.add_argument("--train-seed", type=int, default=20261226)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="take only the first N records (smoke runs; 0 = full dataset)",
    )
    parser.add_argument("--dropout", type=float, default=0.2, help="F1-D16: dropout rate")
    parser.add_argument("--l2", type=float, default=0.02, help="F1-D16: L2 / weight decay")
    parser.add_argument(
        "--architecture",
        choices=["reduce", "attention"],
        default="reduce",
        help="F1-D17: student architecture (attention = TextCatParametricAttention)",
    )
    parser.add_argument(
        "--batch-words-start",
        type=int,
        default=2000,
        help="F1-D18: начальный словный бюджет батча",
    )
    parser.add_argument(
        "--batch-words-stop",
        type=int,
        default=8000,
        help="F1-D18: предельный словный бюджет батча",
    )
    args = parser.parse_args()
    config = TrainingConfig(
        language=args.language,
        dataset_revision=args.revision,
        label_seed=args.label_seed,
        train_seed=args.train_seed,
        iterations=args.iterations,
        patience=args.patience,
        batch_words_start=args.batch_words_start,
        batch_words_stop=args.batch_words_stop,
        dropout=args.dropout,
        l2=args.l2,
        architecture=args.architecture,
    )
    # Гейт детерминизма F1-D9: глобальные ГСЧ засеиваются до обучения, чтобы
    # инициализация thinc (numpy) и перемешивание эпох воспроизводились
    # побайтно между запусками.
    random.seed(config.train_seed)
    np.random.seed(config.train_seed)
    records = load_dataset_records(config.language, revision=config.dataset_revision)
    if args.limit:
        records = limit_records(records, args.limit)
    print(
        f"{config.language}: {len(records)} records from bond005/accept "
        f"(revision {config.dataset_revision or 'latest'})",
        flush=True,
    )
    out = train_student(
        records,
        config,
        Path(args.out_dir),
        label_file=Path(args.labels),
    )
    print(f"artifacts written to {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
