"""F1: positive-share check over a sample of the real corpora (F1-D1).

Streams sentences from the corpus JSONLs (never materializing a whole file),
filters them with the E4/F1 rules, keeps a bounded per-source set, samples
deterministically, scores with the teacher and checks the 20–80% window before
any full labeling. Operational runner; the share is recorded per model.

Usage:
    python scripts/f1_share_check.py --model grammar_ru \\
        --sources summary.jsonl:query:wiki summary_with_responses_part.jsonl:response:llm \\
        [--sample-size 5000] [--seed 42] [--device -1] [--cap-per-source 300000]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterator
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scorers"))

from train.corpora import (
    filter_sentences,
    sample_for_share_check,
    split_into_sentences,
)
from train.label import score_teacher


def stream_sentences(path: Path, field: str) -> Iterator[str]:
    """Построчный стриминг JSONL → предложения (без материализации файла)."""
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError:
                continue
            value = record.get(field)
            if isinstance(value, str) and value.strip():
                yield from split_into_sentences(value)


def collect_kept(
    specs: list[str], base_dir: Path, language: str, cap: int
) -> tuple[list[str], list[dict[str, str]]]:
    """По одному набору отфильтрованных предложений на источник (с капом)."""
    kept: list[str] = []
    source_files: list[dict[str, str]] = []
    for spec in specs:
        path_str, field, kind = spec.split(":")
        if kind not in ("wiki", "llm"):
            raise SystemExit(f"unknown kind {kind!r} in {spec!r}; expected wiki or llm")
        path = Path(path_str)
        if not path.is_absolute():
            path = base_dir / path
        bucket: list[str] = []
        seen: set[str] = set()
        for sentence in stream_sentences(path, field):
            filtered = filter_sentences([sentence], language)
            if not filtered or filtered[0] in seen:
                continue
            seen.add(filtered[0])
            bucket.append(filtered[0])
            if len(bucket) >= cap:
                break
        kept.extend(bucket)
        source_files.append({"kind": kind, "file": path.name, "kept": len(bucket)})
    return kept, source_files


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, help="grammar_ru|grammar_en|readability_ru|readability_en"
    )
    parser.add_argument("--sources", nargs="+", required=True, help="path:field:kind specs")
    parser.add_argument("--base-dir", default=str(Path.home() / "datasets" / "cyclic_rlhf"))
    parser.add_argument("--sample-size", type=int, default=5_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=int, default=-1)
    parser.add_argument("--cap-per-source", type=int, default=300_000)
    parser.add_argument("--out-dir", default="reports/f1-shares")
    args = parser.parse_args()

    language = "ru" if args.model.endswith("_ru") else "en"
    kept, source_files = collect_kept(
        args.sources, Path(args.base_dir), language, args.cap_per_source
    )
    if len(kept) < args.sample_size:
        raise SystemExit(
            f"only {len(kept)} sentences collected; need at least {args.sample_size}"
        )
    sample = sample_for_share_check(kept, args.sample_size, args.seed)
    scores = score_teacher(args.model, sample, device=args.device)
    share = sum(scores) / len(scores)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": args.model,
        "language": language,
        "sample_size": len(sample),
        "seed": args.seed,
        "share": share,
        "in_window": 0.20 <= share <= 0.80,
        "sources": source_files,
    }
    (out_dir / f"{args.model}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"{args.model}: share {share:.3f} over {len(sample)} sentences; "
        f"window {'OK' if payload['in_window'] else 'OUTSIDE'}"
    )
    print(f"artifact: {out_dir}/{args.model}.json")
    return 0 if payload["in_window"] else 1


if __name__ == "__main__":
    sys.exit(main())
