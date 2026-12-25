"""F1: label a built corpus with the teacher and emit Bernoulli hard labels.

Scores every sentence with the teacher (soft scores are saved for F2
diagnostics only), samples hard 0/1 labels with the per-model seed and checks
the 20-80% positive-share window. Writes a labels JSONL and a share report.

Usage:
    python scripts/f1_label.py --model grammar_ru \\
        --corpus data/f1-corpora/ru/grammar_ru.jsonl \\
        --device 0 --out data/f1-corpora/ru/grammar_ru.labels.jsonl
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
    positive_share,
    score_teacher,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, help="grammar_ru|grammar_en|readability_ru|readability_en"
    )
    parser.add_argument("--corpus", required=True, help="corpus JSONL (records with 'text')")
    parser.add_argument("--out", required=True, help="output labels JSONL")
    parser.add_argument("--device", type=int, default=-1)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--label-seed", type=int, default=42)
    args = parser.parse_args()

    texts: list[str] = []
    for line in Path(args.corpus).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if isinstance(record.get("text"), str) and record["text"].strip():
            texts.append(record["text"])
    if not texts:
        raise SystemExit(f"corpus {args.corpus} is empty")

    print(f"scoring {len(texts)} sentences with {args.model}...", flush=True)
    probabilities = score_teacher(args.model, texts, batch=args.batch, device=args.device)
    labels = bernoulli_labels(probabilities, args.label_seed)
    share = positive_share(labels)
    check_positive_share(share)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for text, probability, label in zip(texts, probabilities, labels, strict=True):
            handle.write(
                json.dumps({"text": text, "p": probability, "label": label}, ensure_ascii=False)
                + "\n"
            )
    report = {
        "model": args.model,
        "corpus": str(args.corpus),
        "sentences": len(texts),
        "label_seed": args.label_seed,
        "positive_share": share,
        "in_window": 0.20 <= share <= 0.80,
    }
    Path(str(out_path) + ".share.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"{args.model}: positive share {share:.3f} over {len(texts)}; "
          f"labels -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
