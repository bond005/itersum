"""H10-D6a: D4a register builder (closed source list).

Строит строки-кандидаты ``register.jsonl`` из IBM MTRAG (A, EN) с правами
«по умолчанию запрещено»; выпущенные строки проходят проверку этапа
``sources``. Решения о включении принимает руководитель. Коды выхода: 0 —
успех, 2 — некорректный ввод.

Пример:
    python scripts/h10_register.py mtrag \\
        --source /data/mtrag/reference.jsonl --out-dir runs/H10/data/extracted \\
        --revision e0970de1 --register runs/H10/data/register.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from itersum.evaluation.h10.errors import H10Error
from itersum.evaluation.h10.register import extract_mtrag, write_register


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="h10_register.py", description="H10 D4a register builder")
    subparsers = parser.add_subparsers(dest="command", required=True)
    mtrag = subparsers.add_parser("mtrag", help="build A rows from IBM MTRAG reference.jsonl")
    mtrag.add_argument("--source", metavar="PATH", required=True)
    mtrag.add_argument("--out-dir", metavar="PATH", required=True)
    mtrag.add_argument("--revision", required=True, help="pinned MTRAG revision")
    mtrag.add_argument("--register", metavar="PATH", required=True, help="output register.jsonl")
    mtrag.add_argument("--reviewer", default="lead")
    mtrag.add_argument("--review-ref", default="")
    mtrag.add_argument("--retrieved-utc", default="")
    mtrag.add_argument("--license", default="Apache-2.0")
    mtrag.add_argument("--attribution", default="IBM MTRAG (mt-rag-benchmark)")
    mtrag.add_argument(
        "--exclude-h9",
        metavar="PATH",
        help="H9 mtrag_tasks.csv: whole conversations to exclude (H10-corpus)",
    )
    wiki = subparsers.add_parser(
        "wikipedia", help="build candidate rows from a pages-articles dump"
    )
    wiki.add_argument(
        "--dump", metavar="PATH", required=True,
        help="*-pages-articles-multistream.xml.bz2",
    )
    wiki.add_argument("--out-dir", metavar="PATH", required=True)
    wiki.add_argument("--register", metavar="PATH", required=True, help="output register.jsonl")
    wiki.add_argument("--language", required=True, choices=("ru", "en"))
    wiki.add_argument("--revision", required=True, help="dump date (cutoff), e.g. 2027-01-01")
    wiki.add_argument("--reviewer", default="lead")
    wiki.add_argument("--review-ref", default="lead decision 2027-01-02: public Wikipedia dumps")
    wiki.add_argument(
        "--retrieved-utc",
        default=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    wiki.add_argument("--min-chars", type=int, default=3000)
    wiki.add_argument("--max-rows", type=int, default=None)
    wiki.add_argument("--page-props", metavar="PATH", help="page_props.sql.gz (QID mapping)")
    wiki_hf = subparsers.add_parser(
        "wikipedia-hf", help="build candidate rows from the wikimedia/wikipedia HF parquet"
    )
    wiki_hf.add_argument("--parquet-dir", metavar="PATH", required=True)
    wiki_hf.add_argument("--out-dir", metavar="PATH", required=True)
    wiki_hf.add_argument("--register", metavar="PATH", required=True, help="output register.jsonl")
    wiki_hf.add_argument("--language", required=True, choices=("ru", "en"))
    wiki_hf.add_argument("--revision", required=True, help="snapshot, e.g. 20231101")
    wiki_hf.add_argument("--reviewer", default="lead")
    wiki_hf.add_argument(
        "--review-ref", default="lead decision 2027-01-02: public Wikipedia snapshots"
    )
    wiki_hf.add_argument(
        "--retrieved-utc",
        default=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    wiki_hf.add_argument("--min-chars", type=int, default=3000)
    wiki_hf.add_argument("--max-rows", type=int, default=None)
    wiki_hf.add_argument("--page-props", metavar="PATH", help="page_props.sql.gz (QID mapping)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "mtrag":
            rows, skipped = extract_mtrag(
                Path(args.source),
                Path(args.out_dir),
                revision=args.revision,
                reviewer=args.reviewer,
                review_ref=args.review_ref,
                retrieved_utc=args.retrieved_utc,
                license=args.license,
                attribution=args.attribution,
                exclude_h9=Path(args.exclude_h9) if args.exclude_h9 else None,
            )
            write_register(Path(args.register), rows)
            print(
                json.dumps(
                    {"rows": len(rows), "skipped": skipped},
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )
            return 0
        if args.command == "wikipedia":
            from itersum.evaluation.h10.register import extract_wikipedia

            qids = None
            if args.page_props:
                from itersum.evaluation.h10.wikidata import load_page_props

                qids = load_page_props(Path(args.page_props))
            rows, skipped = extract_wikipedia(
                Path(args.dump),
                Path(args.out_dir),
                language=args.language,
                revision=args.revision,
                reviewer=args.reviewer,
                review_ref=args.review_ref,
                retrieved_utc=args.retrieved_utc,
                qid_by_page_id=qids,
                min_chars=int(args.min_chars),
                max_rows=args.max_rows,
            )
            write_register(Path(args.register), rows)
            print(
                json.dumps(
                    {"rows": len(rows), "skipped": skipped},
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )
            return 0
        if args.command == "wikipedia-hf":
            from itersum.evaluation.h10.register import extract_wikipedia_hf
            from itersum.evaluation.h10.wikidata import load_page_props

            qids = None
            if args.page_props:
                qids = load_page_props(Path(args.page_props))
            rows, skipped = extract_wikipedia_hf(
                Path(args.parquet_dir),
                Path(args.out_dir),
                language=args.language,
                revision=args.revision,
                reviewer=args.reviewer,
                review_ref=args.review_ref,
                retrieved_utc=args.retrieved_utc,
                qid_by_page_id=qids,
                min_chars=int(args.min_chars),
                max_rows=args.max_rows,
            )
            write_register(Path(args.register), rows)
            print(
                json.dumps(
                    {"rows": len(rows), "skipped": skipped},
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )
            return 0
        print("error: unknown command", file=sys.stderr)
        return 2
    except H10Error as exc:
        print(f"error: {exc}", file=sys.stderr)
        return exc.exit_code
    except Exception as exc:  # pragma: no cover — защитный контур
        print(f"error: unexpected failure: {exc!r}", file=sys.stderr)
        return 4


if __name__ == "__main__":
    sys.exit(main())
