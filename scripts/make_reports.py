"""E9: assemble the §9.2 threshold report from the evaluation artifacts.

Usage:
    python scripts/make_reports.py --inputs thresholds.json \\
        --output-dir reports/thresholds

Input JSON: the measured numbers (schema = EvaluationInputs); produced by the
track runners (E6–E8) or assembled by hand from their outputs.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from itersum.evaluation.report import EvaluationInputs, check_thresholds, render_report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, help="measured numbers JSON")
    parser.add_argument("--output-dir", required=True, help="directory for the report")
    args = parser.parse_args()
    inputs = EvaluationInputs(**json.loads(Path(args.inputs).read_text()))
    threshold_report = check_thresholds(inputs)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    header = (
        f"generated: {datetime.now(timezone.utc).isoformat()}\n\n"  # noqa: UP017
    )
    (output_dir / "E9-thresholds.md").write_text(
        header + render_report(threshold_report), encoding="utf-8"
    )
    failed = [row.key for row in threshold_report.rows if row.status == "FAIL"]
    print(f"statuses: {[(row.key, row.status) for row in threshold_report.rows]}")
    if failed:
        print(f"FAILED checks: {failed}")
    print(f"report: {output_dir}/E9-thresholds.md")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
