"""E9-D4: assemble acceptance statistics and the threshold matrix from runs.

Reads paired runs (E1-D7 directories), validates their inventories, assembles
per-language statistics (primary population R > 1, paired bootstrap intervals,
rejection share) and writes the bilingual reports plus ``thresholds.json``.

Pilot runs are validated for their own subset but never populate the acceptance
outputs; pass ``--publish`` to overwrite ``reports/thresholds/``.

Usage:
    python scripts/make_e9_reports.py --run-dir reports/runs/en-gov \\
        --run-dir reports/runs/en-books --output-dir reports/thresholds
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from itersum.evaluation import e9_assembly
from itersum.evaluation.report import check_thresholds, render_report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", action="append", required=True, help="paired run directory")
    parser.add_argument("--output-dir", required=True, help="directory for the reports")
    parser.add_argument("--medical-json", default=None, help="JSON with radgraph inputs (optional)")
    parser.add_argument(
        "--publish", action="store_true", help="acceptance runs only; overwrite the matrix"
    )
    args = parser.parse_args()

    loaded = [e9_assembly.load_run(Path(directory)) for directory in args.run_dir]
    problems: list[str] = []
    for run in loaded:
        problems.extend(e9_assembly.validate_inventory(run))
    if problems:
        for problem in problems:
            print(f"inventory: {problem}", file=sys.stderr, flush=True)
        return 2

    by_language: dict[str, list[e9_assembly.LoadedRun]] = {}
    for run in loaded:
        by_language.setdefault(run.manifest.language, []).append(run)

    has_pilot = any(run.manifest.kind == "pilot" for run in loaded)
    target = Path(args.output_dir)
    if has_pilot and args.publish:
        print("pilot runs cannot publish the acceptance matrix", file=sys.stderr, flush=True)
        return 2
    assembled = e9_assembly.assemble_statistics(by_language)

    statistics_en = e9_assembly.render_statistics_md(assembled, "en")
    statistics_ru = e9_assembly.render_statistics_md(assembled, "ru")

    if args.publish:
        medical: dict[str, object] = {}
        if args.medical_json:
            medical = json.loads(Path(args.medical_json).read_text())
        inputs = e9_assembly.threshold_inputs(assembled, by_language, medical=medical)
        target.mkdir(parents=True, exist_ok=True)
        from dataclasses import asdict

        (target / "thresholds.json").write_text(
            json.dumps(asdict(inputs), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        report = check_thresholds(inputs)
        header = f"generated from runs: {', '.join(sorted(by_language))}\n\n"
        (target / "E9-thresholds.md").write_text(header + render_report(report), encoding="utf-8")
        lines = render_report(report).splitlines()
        lines[0] = "# E9: пороги приёмки §9.2"
        (target / "E9-thresholds_ru.md").write_text(
            header + "\n".join(lines) + "\n", encoding="utf-8"
        )
        (target / "E9-statistics.md").write_text(statistics_en, encoding="utf-8")
        (target / "E9-statistics_ru.md").write_text(statistics_ru, encoding="utf-8")
        print(f"published: {target}")
        print(f"statuses: {[(row.key, row.status) for row in report.rows]}")
        return 1 if any(row.status == "FAIL" for row in report.rows) else 0

    preview = target / "preview"
    preview.mkdir(parents=True, exist_ok=True)
    (preview / "E9-statistics.md").write_text(statistics_en, encoding="utf-8")
    (preview / "E9-statistics_ru.md").write_text(statistics_ru, encoding="utf-8")
    print(f"preview written to {preview} (--publish for the acceptance matrix)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
