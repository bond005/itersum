"""E1: run the paired comparison over a JSONL of documents (E1-D7).

Input JSONL: one ``{"id": ..., "text": ..., "reference": ...}`` per line,
optionally with ``"question"`` (E5-D6, QMSum). Every run lives in
``reports/runs/<run-id>/`` and carries a manifest: conditions are recorded
before generation, the manifest is sealed with artifact hashes afterwards,
and a rerun resumes by skipping completed ``(id, method)`` keys only when the
input and the config still match.

Usage:
    python scripts/run_paired.py --input docs.jsonl --config config.json \\
        --run-id en-pilot --kind pilot --task en-ladder --lang en
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import platform
import subprocess
import sys
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

from itersum.config import SummarizerConfig
from itersum.evaluation import runs
from itersum.evaluation.paired import (
    DEFAULT_METRICS,
    PairedDocument,
    PairedReport,
    PairedRow,
    compute_deltas,
    run_paired,
)
from itersum.evaluation.runs import RunManifest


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
                id=str(data["id"]),
                text=str(data["text"]),
                reference=str(data["reference"]),
                question=str(data["question"]) if data.get("question") else None,
            )
        )
    if not documents:
        raise SystemExit(f"no documents in {path}")
    ids = [document.id for document in documents]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"duplicate document IDs in {path}")
    return documents


def load_rows(path: Path) -> list[PairedRow]:
    if not path.exists():
        return []
    rows: list[PairedRow] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        data = json.loads(line)
        data["warnings"] = tuple(data.get("warnings") or ())
        rows.append(PairedRow(**data))
    return rows


def rows_jsonl(rows: list[PairedRow]) -> str:
    return "".join(json.dumps(asdict(row), ensure_ascii=False) + "\n" for row in rows)


def render_report(
    rows: list[PairedRow], report: PairedReport, config: SummarizerConfig, revision: str
) -> str:
    lines = [
        "# E1: paired comparison report",
        "",
        f"- generated: {datetime.now(timezone.utc).isoformat()}",  # noqa: UP017
        f"- git revision: {revision}",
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
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="JSONL of documents")
    parser.add_argument("--config", required=True, help="SummarizerConfig JSON (to_json format)")
    parser.add_argument("--run-id", required=True, help="run identifier (E1-D7)")
    parser.add_argument(
        "--kind", required=True, choices=("pilot", "acceptance"), help="run purpose (E1-D7)"
    )
    parser.add_argument("--task", required=True, help="task or corpus name (E1-D7)")
    parser.add_argument("--lang", default="en", choices=("ru", "en"), help="metrics language")
    parser.add_argument(
        "--metrics",
        default=",".join(DEFAULT_METRICS),
        help="comma-separated metric subset (default: all E1 metrics)",
    )
    parser.add_argument("--output-dir", default=None, help="override for the run directory")
    parser.add_argument("--cache-dir", default=None, help="override for the LLM response cache")
    parser.add_argument("--expected-ids", default=None, help="file with one expected ID per line")
    parser.add_argument(
        "--source-groups", default=None, help="JSON file mapping IDs to source keys (bootstrap)"
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    config_path = Path(args.config)
    config = SummarizerConfig.from_json(json.loads(config_path.read_text()))
    documents = load_documents(args.input)
    run_dir = Path(args.output_dir) if args.output_dir else Path("reports/runs") / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    cache_dir = args.cache_dir if args.cache_dir else str(run_dir / "llm-cache")
    # Изоляция кэша (E1-D7): если конфигурация не указывает каталог явно,
    # каждый запуск получает собственное пространство ответов.
    if not config.client.cache_dir:
        config = replace(
            config,
            client=replace(config.client, cache_dir=cache_dir),
        )

    input_sha256 = hashlib.sha256(input_path.read_bytes()).hexdigest()
    config_json = config.to_json()
    metric_names = tuple(name.strip() for name in args.metrics.split(",") if name.strip())
    expected_ids: tuple[str, ...] = ()
    if args.expected_ids:
        expected_ids = tuple(
            sorted(
                {
                    line.strip()
                    for line in Path(args.expected_ids).read_text(encoding="utf-8").splitlines()
                    if line.strip()
                }
            )
        )
    source_groups: dict[str, str] = {}
    if args.source_groups:
        source_groups = json.loads(Path(args.source_groups).read_text(encoding="utf-8"))
    manifest_path = run_dir / "manifest.json"
    if manifest_path.exists():
        previous = runs.load_manifest(manifest_path)
        runs.assert_resumable(previous, input_sha256, config_json)
        manifest = previous
    else:
        manifest = RunManifest(
            run_id=args.run_id,
            kind=args.kind,
            task=args.task,
            language=args.lang,
            git_revision=git_revision(),
            created_at=datetime.now(timezone.utc).isoformat(),  # noqa: UP017
            input_sha256=input_sha256,
            config=config_json,
            metric_names=metric_names,
            expected_ids=expected_ids,
            source_groups=source_groups,
            cache_dir=cache_dir,
        )
        runs.save_manifest(manifest, manifest_path)

    rows_path = run_dir / "paired_results.jsonl"
    completed = runs.completed_keys(rows_path)

    def checkpoint(row: PairedRow) -> None:
        """Построчная контрольная точка: строка сразу попадает в файл (E1-D7)."""
        with rows_path.open("a", encoding="utf-8") as handle:
            handle.write(rows_jsonl([row]))

    new_rows = asyncio.run(run_paired(documents, config, completed=completed, on_row=checkpoint))
    if new_rows:
        # Последняя попытка ключа остаётся в файле: старые строки с ошибкой
        # заменяются свежими результатами (история сбоев — в журнале запуска).
        retried = {(row.id, row.method) for row in new_rows}
        kept = [row for row in load_rows(rows_path) if (row.id, row.method) not in retried]
        rows = kept + list(new_rows)
        rows_path.write_text(rows_jsonl(rows), encoding="utf-8")
        print(f"new rows: {len(new_rows)}; completed keys: {len(completed)}", flush=True)
    else:
        rows = load_rows(rows_path)

    report = compute_deltas(
        rows,
        documents,
        lang=args.lang,
        cache_dir=str(run_dir / "metrics-cache"),
        metrics=metric_names,
    )
    (run_dir / "paired_report.md").write_text(
        render_report(rows, report, config, git_revision()), encoding="utf-8"
    )
    metrics_path = run_dir / "metrics.jsonl"
    metrics_path.write_text(
        "".join(
            json.dumps(
                {
                    "id": key[0],
                    "method": key[1],
                    "metrics": values,
                    "hash": report.metrics_hash,
                },
                ensure_ascii=False,
            )
            + "\n"
            for key, values in sorted(report.by_arm.items())
        ),
        encoding="utf-8",
    )

    sealed = runs.seal_manifest(
        manifest,
        {
            "rows": rows_path,
            "metrics": metrics_path,
            "report": run_dir / "paired_report.md",
        },
    )
    runs.save_manifest(sealed, manifest_path)

    succeeded = len(rows) - sum(1 for row in rows if row.error is not None)
    print(
        f"run {args.run_id}: {len(rows)} rows ({succeeded} succeeded), "
        f"comparable IDs: {len(report.by_id)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
