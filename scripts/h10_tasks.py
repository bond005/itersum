"""H10-D4a/D2: построитель задач A-трека из реестра MTRAG (тонкая команда).

Строит ``texts.jsonl`` (свидетельства и эталоны) и ``tasks.jsonl`` пилота из
утверждённого реестра, таблиц ``sources`` и ``split``. Длина эталона считается
токенизатором GTE (D5a); корзины D2: 1–512 … 4097–8192, не более 12 задач на
корзину, квоты не дополняются. Идемпотентно; требует extra ``itersum[eval]``.

Пример:
    python scripts/h10_tasks.py mtrag \\
        --register runs/H10/data/register-pilot-r1.jsonl \\
        --sources runs/H10/pilot/sources.jsonl \\
        --split runs/H10/pilot/split.jsonl \\
        --run-root runs/H10/pilot \\
        --reference runs/H10/data/mtrag-reference.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from itersum.evaluation.h10.errors import H10Error
from itersum.evaluation.h10.tasks import D2_BINS, build_mtrag_a_tasks


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="h10_tasks.py", description="H10 A-track task builder")
    subparsers = parser.add_subparsers(dest="command", required=True)
    mtrag = subparsers.add_parser("mtrag", help="build A tasks from the MTRAG register")
    mtrag.add_argument("--register", metavar="PATH", required=True)
    mtrag.add_argument("--sources", metavar="PATH", required=True)
    mtrag.add_argument("--split", metavar="PATH", required=True)
    mtrag.add_argument("--run-root", metavar="PATH", required=True)
    mtrag.add_argument("--reference", metavar="PATH", help="MTRAG reference.jsonl (domains)")
    mtrag.add_argument("--max-per-bin", type=int, default=12)
    mtrag.add_argument("--language", default="en")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "mtrag":
            from itersum.evaluation.h10.run import tokenizer_for

            counts = build_mtrag_a_tasks(
                Path(args.register),
                Path(args.sources),
                Path(args.split),
                Path(args.run_root),
                count_tokens=tokenizer_for("gte"),
                bins=D2_BINS,
                max_per_bin=int(args.max_per_bin),
                reference=Path(args.reference) if args.reference else None,
                language=args.language,
            )
            print(json.dumps(counts, ensure_ascii=False, separators=(",", ":")))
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
