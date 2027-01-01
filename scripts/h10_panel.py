"""H10-D4c: калибровочная панель — формы асессорам и приём ответов (тонкая команда).

``build`` собирает CSV-формы читателей (нейтральные form_id, случайный порядок
сторон, маскировка, повторная десятая часть) и закрытый маппинг
``panel/mapping.json``. ``ingest`` принимает заполненную форму и дописывает
человеческие отзывы в ``reviews.jsonl`` (основные — view 0, повторы — view 99).

Примеры:
    python scripts/h10_panel.py build --run-root runs/H10/pilot
    python scripts/h10_panel.py ingest --run-root runs/H10/pilot \
        --reader h1 --form runs/H10/pilot/panel/forms/h1.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from itersum.evaluation.h10.errors import H10Error
from itersum.evaluation.h10.panel import build_panel, ingest_panel


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="h10_panel.py", description="H10 calibration panel")
    subparsers = parser.add_subparsers(dest="command", required=True)
    build = subparsers.add_parser("build", help="build assessor forms")
    build.add_argument("--run-root", metavar="PATH", required=True)
    build.add_argument("--readers", nargs="+", default=["h1", "h2"])
    build.add_argument("--seed", type=int, default=42)
    build.add_argument("--repeat-ratio", type=float, default=0.1)
    ingest = subparsers.add_parser("ingest", help="ingest one filled form")
    ingest.add_argument("--run-root", metavar="PATH", required=True)
    ingest.add_argument("--reader", required=True)
    ingest.add_argument("--form", metavar="PATH", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            counts = build_panel(
                Path(args.run_root),
                readers=tuple(args.readers),
                seed=int(args.seed),
                repeat_ratio=float(args.repeat_ratio),
            )
            print(json.dumps(counts, ensure_ascii=False, separators=(",", ":")))
            return 0
        if args.command == "ingest":
            counts = ingest_panel(Path(args.run_root), args.reader, Path(args.form))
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
