"""F1-D8: label whole multi-sentence summaries (target-domain long texts).

The deployment contract (F1-D4) scores a candidate text per sentence and
averages the positive probability. A summary row therefore receives the mean
of its sentences' combined probabilities: each sentence is scored by the
grammar and readability teachers, the harmonic mean is taken per sentence,
and the summary's `p` is the average over its sentences. The hard label is a
Bernoulli draw of `p` with the fixed seed.

Records: JSONL with a `response` field (whole summary text), e.g. the
October meno-lite-0.2 file and the `summary_responses_*` generation outputs.

Usage:
    python scripts/f1_label_summaries.py --language en \
        --records data/f1-corpora/en/summary_responses_en_meno.jsonl \
        --model meno --cap 3000 --device 0 \
        --out data/f1-corpora/en/en.summary_labels_meno.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scorers"))

from train.corpora import filter_sentences, split_into_sentences  # noqa: E402
from train.label import (  # noqa: E402
    bernoulli_labels,
    combine_signal,
    score_teacher,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", required=True, help="ru | en")
    parser.add_argument("--records", required=True, type=Path, help="JSONL with 'response'")
    parser.add_argument("--model", required=True, help="provenance label (e.g. meno, giga31)")
    parser.add_argument("--cap", type=int, default=0, help="max summaries to label (0 = all)")
    parser.add_argument("--device", type=int, default=-1)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--label-seed", type=int, default=42)
    parser.add_argument(
        "--signal",
        choices=["grammar", "combined"],
        default="grammar",
        help="distillation target (F1-D20): grammar = p_grammar only; "
        "combined = legacy F1-D3 harmonic mean",
    )
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.language not in ("ru", "en"):
        raise SystemExit(f"--language must be ru or en, got {args.language!r}")

    summaries: list[str] = []
    seen: set[str] = set()
    for line in args.records.read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError:
            continue
        response = record.get("response")
        if not isinstance(response, str) or not response.strip():
            continue
        text = response.strip()
        if text in seen:
            continue
        seen.add(text)
        summaries.append(text)
        if args.cap and len(summaries) >= args.cap:
            break
    if not summaries:
        raise SystemExit(f"no usable responses in {args.records}")

    # Предложения всех саммари одним потоком; индекс предложения -> индекс саммари.
    sentence_texts: list[str] = []
    sentence_summary: list[int] = []
    summary_sentences: list[list[str]] = []
    for index, summary in enumerate(summaries):
        sentences = [
            sentence
            for part in split_into_sentences(summary)
            for sentence in filter_sentences([part], args.language)
        ]
        summary_sentences.append(sentences)
        for sentence in sentences:
            sentence_texts.append(sentence)
            sentence_summary.append(index)

    print(
        f"{len(summaries)} summaries, {len(sentence_texts)} sentences; "
        f"grammar teacher...",
        flush=True,
    )
    p_grammar = score_teacher(
        f"grammar_{args.language}", sentence_texts, batch=args.batch, device=args.device
    )
    if args.signal == "grammar":
        # F1-D20: читабельность покинула цель дистилляции — вызова нет.
        p_readability: list[float] | None = None
        combined = [combine_signal(g, signal="grammar") for g in p_grammar]
    else:
        print("readability teacher...", flush=True)
        p_readability = score_teacher(
            f"readability_{args.language}", sentence_texts, device=args.device
        )
        combined = [
            combine_signal(g, r, signal="combined")
            for g, r in zip(p_grammar, p_readability, strict=True)
        ]
    combined_by_summary: dict[int, list[float]] = {}
    grammar_by_summary: dict[int, list[float]] = {}
    readability_by_summary: dict[int, list[float]] = {}
    for sentence_index, summary_index in enumerate(sentence_summary):
        combined_by_summary.setdefault(summary_index, []).append(combined[sentence_index])
        grammar_by_summary.setdefault(summary_index, []).append(p_grammar[sentence_index])
        if p_readability is not None:
            readability_by_summary.setdefault(summary_index, []).append(
                p_readability[sentence_index]
            )

    probabilities: list[float] = []
    labeled: list[str] = []
    grammar_per_summary: list[float] = []
    readability_per_summary: list[float | None] = []
    for index, summary in enumerate(summaries):
        values = combined_by_summary.get(index)
        if not values:
            continue
        probabilities.append(sum(values) / len(values))
        grammar_per_summary.append(
            sum(grammar_by_summary[index]) / len(grammar_by_summary[index])
        )
        readability_per_summary.append(
            sum(readability_by_summary[index]) / len(readability_by_summary[index])
            if p_readability is not None
            else None
        )
        labeled.append(summary)
    labels = bernoulli_labels(probabilities, args.label_seed)

    out_path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for text, p, label, g, r in zip(
            labeled,
            probabilities,
            labels,
            grammar_per_summary,
            readability_per_summary,
            strict=True,
        ):
            row: dict[str, object] = {
                "text": text,
                "p": p,
                "label": label,
                "source": "summaries",
                "provenance": {"model": args.model, "signal": args.signal},
            }
            if args.signal == "grammar":
                # F1-D20: компонент — грамматика; p и p_grammar совпадают.
                row["p_grammar"] = g
            else:
                # контракт провенанса F1-D20: компоненты persist всегда.
                row["p_grammar"] = g
                row["p_readability"] = r
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    share = sum(labels) / len(labels)
    print(f"{args.model}: {len(labeled)} summaries, positive share {share:.3f} -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
