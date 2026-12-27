"""F1-D20: relabel summary pools with the grammar-only teacher signal.

Reads the existing summary label files (text, p, label, provenance), splits
each summary into sentences (the F1-D8 deployment contract), scores the
grammar teacher per sentence (with a cross-pool sentence cache), averages per
summary and writes grammar-only rows: p := mean(p_grammar), a Bernoulli label
of p (fixed seed) and the persisted `p_grammar` component (provenance
contract: labeling components are never discarded again).

Usage:
    python3 scripts/f1_relabel_summaries_grammar.py --language ru \
        --labels data/f1-corpora/ru/ru.summary_labels_meno.jsonl [...] \
        --device 0 --batch 32 --seed 42 --out-dir data/f1-corpora/ru/grammar_only
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scorers"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from train.corpora import filter_sentences, split_into_sentences  # noqa: E402
from train.label import bernoulli_labels, group_mean, score_teacher  # noqa: E402


def relabel_pool(
    path: Path,
    sentence_cache: dict[str, float],
    args: argparse.Namespace,
    out_dir: Path,
) -> tuple[int, int]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    summaries: list[str] = []
    keep_rows: list[dict[str, object]] = []
    summary_sentences: list[list[str]] = []
    for row in rows:
        text = str(row.get("text", ""))
        if not text.strip():
            continue
        sentences = [
            sentence
            for part in split_into_sentences(text)
            for sentence in filter_sentences([part], args.language)
        ]
        if not sentences:
            continue
        summaries.append(text)
        keep_rows.append(row)
        summary_sentences.append(sentences)

    pending: list[str] = []
    seen_in_pool: set[str] = set()
    for sentences in summary_sentences:
        for sentence in sentences:
            if sentence not in sentence_cache and sentence not in seen_in_pool:
                seen_in_pool.add(sentence)
                pending.append(sentence)
    print(
        f"{path.name}: {len(summaries)} summaries, "
        f"{len(pending)} new sentences to score "
        f"(cache hit {sum(len(s) for s in summary_sentences) - len(pending)})",
        flush=True,
    )
    if pending:
        scores = score_teacher(
            f"grammar_{args.language}", pending, batch=args.batch, device=args.device
        )
        for sentence, score in zip(pending, scores, strict=True):
            sentence_cache[sentence] = score

    probabilities: list[float] = []
    for sentences in summary_sentences:
        values = [sentence_cache[sentence] for sentence in sentences]
        probabilities.append(group_mean(values, [0] * len(values), 1)[0])
    labels = bernoulli_labels(probabilities, seed=args.seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{path.stem}.grammar.jsonl"
    with out_path.open("w", encoding="utf-8") as handle:
        for row, probability, label in zip(
            keep_rows, probabilities, labels, strict=True
        ):
            handle.write(
                json.dumps(
                    {
                        "text": row["text"],
                        "p": probability,
                        "label": label,
                        "source": row.get("source", "summaries"),
                        "provenance": row.get("provenance", {}),
                        "p_grammar": probability,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    share = sum(labels) / len(labels)
    print(
        f"  -> {out_path.name}: {len(probabilities)} rows, "
        f"positive share {share:.3f}",
        flush=True,
    )
    return len(probabilities), len(pending)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", required=True, choices=["ru", "en"])
    parser.add_argument("--labels", required=True, nargs="+", type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()

    cache: dict[str, float] = {}
    total_rows = 0
    total_scored = 0
    for path in args.labels:
        rows, scored = relabel_pool(path, cache, args, args.out_dir)
        total_rows += rows
        total_scored += scored
    print(
        f"done: {total_rows} grammar-only summary rows, "
        f"{total_scored} sentences scored fresh "
        f"({len(cache)} unique sentences cached)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
