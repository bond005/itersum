"""F1-D3/D6: incremental combined labeling after a corpus rebuild.

The teachers are deterministic functions of the text, so rows whose text is
unchanged keep their previous teacher scores; only new rows are scored (on
the GPU). The harmonic combination and the Bernoulli labels are recomputed
over the final corpus order with the fixed seed, so the output is identical
to a full relabel run (up to teacher-inference determinism on the same
hardware).

Usage:
    python scripts/f1_label_incremental.py --language en \
        --corpus data/f1-corpora/en/en.jsonl \
        --base data/f1-corpora/en/en.labels.jsonl \
        --device 0 --out data/f1-corpora/en/en.labels.jsonl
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
    parser.add_argument(
        "--base", required=True, help="previous labels JSONL with p_grammar/p_readability"
    )
    parser.add_argument("--out", required=True, help="output labels JSONL")
    parser.add_argument("--device", type=int, default=-1)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--label-seed", type=int, default=42)
    args = parser.parse_args()
    if args.language not in ("ru", "en"):
        raise SystemExit(f"--language must be ru or en, got {args.language!r}")

    base: dict[str, tuple[float, float]] = {}
    for line in Path(args.base).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        text = record.get("text")
        if (
            isinstance(text, str)
            and "p_grammar" in record
            and "p_readability" in record
        ):
            base[text] = (float(record["p_grammar"]), float(record["p_readability"]))

    texts: list[str] = []
    for line in Path(args.corpus).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if isinstance(record.get("text"), str) and record["text"].strip():
            texts.append(record["text"])
    if not texts:
        raise SystemExit(f"corpus {args.corpus} is empty")

    new_texts = [text for text in texts if text not in base]
    reused = len(texts) - len(new_texts)
    print(f"corpus {len(texts)}: {reused} reused, {len(new_texts)} to score", flush=True)
    if not base:
        raise SystemExit(f"--base {args.base} has no usable rows")

    p_grammar: list[float] = []
    p_readability: list[float] = []
    if new_texts:
        print(f"grammar teacher over {len(new_texts)} new sentences...", flush=True)
        new_grammar = score_teacher(
            f"grammar_{args.language}", new_texts, batch=args.batch, device=args.device
        )
        print("readability teacher...", flush=True)
        new_readability = score_teacher(
            f"readability_{args.language}", new_texts, device=args.device
        )
        scored: dict[str, tuple[float, float]] = dict(
            zip(new_texts, zip(new_grammar, new_readability, strict=True), strict=True)
        )
        for text in texts:
            if text in scored:
                g, r = scored[text]
            else:
                g, r = base[text]
            p_grammar.append(g)
            p_readability.append(r)
    else:
        for text in texts:
            g, r = base[text]
            p_grammar.append(g)
            p_readability.append(r)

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
        "base": str(args.base),
        "sentences": len(texts),
        "reused": reused,
        "scored_new": len(new_texts),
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
