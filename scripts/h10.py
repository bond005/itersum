"""H10-D6a: thin command for offline stages (check/select/run).

Сеть закрыта по умолчанию; живые вызовы требуют явного ``--live`` и в первом
этапе не реализованы. Коды выхода: 0 — успех, 2 — некорректный ввод или права,
3 — бюджет/внешний сбой, 4 — нарушение целостности, 5 — нет допустимого выбора.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from itersum.evaluation.h10.errors import H10Error
from itersum.evaluation.h10.pipeline import (
    run_check_fixture,
    run_check_manifest,
    run_select_manifest,
)
from itersum.evaluation.h10.run import run_stage


def build_parser() -> argparse.ArgumentParser:
    """Аргументы командной строки по целевому синтаксису D6a."""
    parser = argparse.ArgumentParser(prog="h10.py", description="H10 offline stages (D6a)")
    subparsers = parser.add_subparsers(dest="command", required=True)

    check = subparsers.add_parser("check", help="validate a fixture or a manifest offline")
    source = check.add_mutually_exclusive_group(required=True)
    source.add_argument("--fixture", metavar="PATH", help="reduced matrix (offline contract only)")
    source.add_argument("--manifest", metavar="PATH", help="H10.1 manifest")
    mode = check.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="no network (default)")
    mode.add_argument("--live", action="store_true", help="allow network (not implemented)")
    check.add_argument("--out", metavar="PATH", help="write the result here instead of stdout")

    select = subparsers.add_parser("select", help="select configs on development offline")
    select.add_argument("--manifest", metavar="PATH", required=True)
    select.add_argument("--language", required=True)
    select.add_argument("--task", required=True)
    select.add_argument("--bin", required=True)
    select_mode = select.add_mutually_exclusive_group()
    select_mode.add_argument("--offline", action="store_true", help="no network (default)")
    select_mode.add_argument("--live", action="store_true", help="allow network (not implemented)")
    select.add_argument("--pilot", action="store_true",
                        help="pilot fold simulation on the pilot split (D6a)")
    select.add_argument("--bootstrap", type=int, default=0,
                        help="cluster-draw selection frequencies (D5b.6, 0 = off)")
    select.add_argument("--out", metavar="PATH", help="write selection.json here instead of stdout")

    run = subparsers.add_parser("run", help="run one stage of the D6a pipeline")
    run.add_argument("--manifest", metavar="PATH", required=True)
    run.add_argument("--stage", required=True)
    run.add_argument("--resume", action="store_true")
    run_mode = run.add_mutually_exclusive_group()
    run_mode.add_argument("--offline", action="store_true", help="no network (default)")
    run_mode.add_argument(
        "--live", action="store_true", help="require live adapters (milestone 3)"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Точка входа CLI; возвращает код выхода по контракту D6a."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "check":
            out = Path(args.out) if args.out else None
            if args.fixture is not None:
                if args.live:
                    print("error: fixture check must stay offline (H10-D6a)", file=sys.stderr)
                    return 2
                return run_check_fixture(Path(args.fixture), out)
            return run_check_manifest(Path(args.manifest), out)
        if args.command == "select":
            if args.live:
                print(
                    "error: select has no live operations in this milestone (H10-D6a)",
                    file=sys.stderr,
                )
                return 2
            out = Path(args.out) if args.out else None
            if args.pilot:
                from itersum.evaluation.h10.pipeline import run_select_manifest_pilot

                return run_select_manifest_pilot(
                    Path(args.manifest), args.language, args.task, args.bin, out
                )
            return run_select_manifest(
                Path(args.manifest),
                args.language,
                args.task,
                args.bin,
                out,
                bootstrap_draws=args.bootstrap,
            )
        if args.command == "run":
            manifest = Path(args.manifest)
            try:
                import json

                data = json.loads(manifest.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                from itersum.evaluation.h10.errors import InvalidInputError

                raise InvalidInputError(f"cannot read manifest {manifest}: {exc}") from exc
            return run_stage(
                data,
                manifest,
                args.stage,
                resume=args.resume,
                live=args.live,
            )
        print(
            "error: unknown command", file=sys.stderr,
        )
        return 2
    except H10Error as exc:
        print(f"error: {exc}", file=sys.stderr)
        return exc.exit_code
    except Exception as exc:  # pragma: no cover — защитный контур
        print(f"error: unexpected failure: {exc!r}", file=sys.stderr)
        return 4


if __name__ == "__main__":
    sys.exit(main())
