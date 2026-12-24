"""E1: run the paired comparison over a JSONL of documents.

Input JSONL: one ``{"id": ..., "text": ..., "reference": ...}`` per line.
Writes ``paired_results.jsonl`` (rows) and ``paired_report.md``.

Usage:
    python scripts/run_paired.py --input docs.jsonl --config config.json \\
        --output-dir reports/paired [--lang ru] [--cache-dir ~/.cache/itersum/eval-cache]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import platform
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from itersum.config import SummarizerConfig
from itersum.evaluation.paired import PairedDocument, compute_deltas, run_paired


def git_revision() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def load_documents(path: str) -> list[PairedDocument]:
    documents: list[PairedDocument] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        data = json.loads(line)
        documents.append(
            PairedDocument(
                id=str(data["id"]), text=str(data["text"]), reference=str(data["reference"])
            )
        )
    if not documents:
        raise SystemExit(f"no documents in {path}")
    return documents


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="JSONL of documents")
    parser.add_argument("--config", required=True, help="SummarizerConfig JSON (to_json format)")
    parser.add_argument("--output-dir", required=True, help="directory for the report artifacts")
    parser.add_argument("--lang", default="auto", help="ru/en/auto (default auto)")
    parser.add_argument("--cache-dir", default=None, help="evaluation cache directory")
    args = parser.parse_args()

    config = SummarizerConfig.from_json(json.loads(Path(args.config).read_text()))
    documents = load_documents(args.input)
    rows = asyncio.run(run_paired(documents, config))
    report = compute_deltas(rows, documents, lang=args.lang, cache_dir=args.cache_dir)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows_jsonl = "\n".join(json.dumps(asdict(row), ensure_ascii=False) for row in rows) + "\n"
    (output_dir / "paired_results.jsonl").write_text(rows_jsonl, encoding="utf-8")

    lines = [
        "# E1: paired comparison report",
        "",
        f"- generated: {datetime.now(timezone.utc).isoformat()}",  # noqa: UP017
        f"- git revision: {git_revision()}",
        f"- platform: {platform.platform()}",
        f"- config: `{json.dumps(config.to_json(), ensure_ascii=False)}`",
        "",
        "## Rows",
        "",
        "| id | method | length | requests | input | output | cache | time_s | error |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row.id} | {row.method} | {row.length_tokens} | {row.requests} | "
            f"{row.input_tokens} | {row.output_tokens} | {row.cache_hits} | "
            f"{row.wall_time_s:.3f} | {row.error or ''} |"
        )
    lines += ["", "## Metric deltas (itersum − baseline) per ID", ""]
    if report.by_id:
        metric_names = sorted(next(iter(report.by_id.values())))
        lines.append("| id | " + " | ".join(metric_names) + " |")
        lines.append("|---|" + "---|" * len(metric_names))
        for document_id, deltas in sorted(report.by_id.items()):
            cells = " | ".join(f"{deltas[name]:.4f}" for name in metric_names)
            lines.append(f"| {document_id} | {cells} |")
    else:
        lines.append("(no comparable IDs)")
    if report.excluded_ids:
        lines += ["", "## Excluded IDs (one arm failed)", "", ", ".join(report.excluded_ids)]
    lines.append("")
    (output_dir / "paired_report.md").write_text("\n".join(lines), encoding="utf-8")

    succeeded = len(rows) - sum(1 for row in rows if row.error is not None)
    print(f"rows: {len(rows)} ({succeeded} succeeded), comparable IDs: {len(report.by_id)}")
    print(f"artifacts: {output_dir}/paired_results.jsonl, {output_dir}/paired_report.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
