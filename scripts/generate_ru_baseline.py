"""E4: generate the bundled RU rescale baseline (marked `model`; run manually).

Usage:
    python scripts/generate_ru_baseline.py \\
        --gazeta data/gazeta-sentences.txt --wikipedia data/wiki-sentences.txt \\
        --out src/itersum/evaluation/data/bertscore_baseline_ru.json

Требует установленного extra ``itersum[eval]`` и корпусов-носителей:
Gazeta и русская Википедия, по одному предложению на строку.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from itersum.evaluation.baselines import baseline_file_hash, generate_ru_baseline, load_baseline


def load_sentences(path: str) -> list[str]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gazeta", required=True, help="Gazeta sentence file (one per line)")
    parser.add_argument(
        "--wikipedia", required=True, help="Wikipedia sentence file (one per line)"
    )
    parser.add_argument("--out", required=True, help="output baseline JSON")
    parser.add_argument("--n-pairs-per-corpus", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None, help="torch device (cpu/cuda)")
    args = parser.parse_args()
    gazeta = load_sentences(args.gazeta)
    wiki = load_sentences(args.wikipedia)
    if len(gazeta) < args.n_pairs_per_corpus or len(wiki) < args.n_pairs_per_corpus:
        parser.error("each corpus must contain at least --n-pairs-per-corpus sentences")
    generate_ru_baseline(
        args.out,
        gazeta,
        wiki,
        n_pairs_per_corpus=args.n_pairs_per_corpus,
        seed=args.seed,
        device=args.device,
    )
    baseline = load_baseline(args.out)
    print(f"mean={baseline.mean:.6f} std={baseline.std:.6f} n_pairs={baseline.n_pairs}")
    print(f"config_hash={baseline.config_hash}")
    print(f"file_sha256={baseline_file_hash(args.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
