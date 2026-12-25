"""F1-D3: combined per-language labeling (harmonic mean of the two teachers).

Scores every sentence with the grammar and the readability teacher of the
language, combines the probabilities with the harmonic mean, samples hard
Bernoulli labels and checks the 20–80% share window. Writes a labels JSONL
(text, p, p_grammar, p_readability, label) and a share report.

Usage:
    python scripts/f1_label_combined.py --language ru \
        --corpus data/f1-corpora/ru/ru.jsonl \
        --device 0 --out data/f1-corpora/ru/ru.labels.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scorers"))

from train.label import (  # noqa: E402
    bernoulli_labels,
    check_positive_share,
    harmonic_mean,
    positive_share,
    score_teacher,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", required=True, help="ru | en")
    parser.add_argument("--corpus", required=True, help="corpus JSONL (records with 'text')")
    parser.add_argument("--out", required=True, help="output labels JSONL")
    parser.add_argument("--device", type=int, default=-1)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--label-seed", type=int, default=42)
    args = parser.parse_args()
    if args.language not in ("ru", "en"):
        raise SystemExit(f"--language must be ru or en, got {args.language!r}")

    texts: list[str] = []
    for line in Path(args.corpus).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if isinstance(record.get("text"), str) and record["text"].strip():
            texts.append(record["text"])
    if not texts:
        raise SystemExit(f"corpus {args.corpus} is empty")

    print(f"grammar teacher over {len(texts)} sentences...", flush=True)
    p_grammar = score_teacher(
        f"grammar_{args.language}", texts, batch=args.batch, device=args.device
    )
    print("readability teacher...", flush=True)
    p_readability = score_teacher(f"readability_{args.language}", texts, device=args.device)
    probabilities = [
        harmonic_mean(g, r) for g, r in zip(p_grammar, p_readability, strict=True)
    ]
    labels = bernoulli_labels(probabilities, args.label_seed)
    share = positive_share(labels)
    check_positive_share(share)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for text, p, g, r, label in zip(
            texts, probabilities, p_grammar, p_readability, labels, strict=True
        ):
            handle.write(
                json.dumps(
                    {"text": text, "p": p, "p_grammar": g, "p_readability": r, "label": label},
                    ensure_ascii=False,
                )
                + "\n"
            )
    report = {
        "language": args.language,
        "corpus": str(args.corpus),
        "sentences": len(texts),
        "label_seed": args.label_seed,
        "combination": "harmonic mean of grammar and readability teachers",
        "positive_share": share,
        "in_window": 0.20 <= share <= 0.80,
    }
    Path(str(out_path) + ".share.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"{args.language}: positive share {share:.3f} over {len(texts)}; labels -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
