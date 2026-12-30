"""E8: run the medical track through ItersumLM (spec v1.4 §9.1, table 11).

Ворота прав: ``--allow-mimic`` обязателен для скачивания производных MIMIC
данных; без подтверждённого разрешения задача ``mimic_repsum`` исключается,
а трек помечается BLOCKED в отчёте E9.

Usage:
    python scripts/run_med_eval.py --config config.json \\
        --output-dir reports/med [--allow-mimic] [--limit 100]
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

from itersum.config import SummarizerConfig
from itersum.evaluation import TASKS_DIR, medical
from itersum.evaluation.ladder import serializable_samples
from itersum.evaluation.lm_eval_backend import (
    ItersumLM,
    _load_lm_eval,
    postprocess_samples,
)
from itersum.evaluation.medical import MedicalGate, tasks_for_gate


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="SummarizerConfig JSON (to_json format)")
    parser.add_argument("--output-dir", required=True, help="directory for the artifacts")
    parser.add_argument("--allow-mimic", action="store_true", help="permission gate flag (E8-D1)")
    parser.add_argument("--limit", type=int, default=None, help="per-task example limit")
    parser.add_argument("--lang", default="auto")
    parser.add_argument("--cache-dir", default=None, help="evaluation cache directory")
    parser.add_argument(
        "--tasks", default=None, help="comma-separated task subset (default: all allowed)"
    )
    parser.add_argument(
        "--radgraph-json", default=None, help="standalone F1-RadGraph results (E8-D2)"
    )
    args = parser.parse_args()

    gate = MedicalGate(
        permission_verified=args.allow_mimic,
        allow_mimic=args.allow_mimic,
        statement=(
            "PhysioNet DUA and mirror terms checked and honored"
            if args.allow_mimic
            else "permission not verified; MIMIC-derived data excluded (E8-D1)"
        ),
    )
    tasks = tasks_for_gate(gate)
    if args.tasks:
        wanted = [name.strip() for name in args.tasks.split(",") if name.strip()]
        unknown = [name for name in wanted if name not in tasks]
        if unknown:
            raise SystemExit(f"unknown or blocked tasks {unknown}; allowed: {list(tasks)}")
        tasks = tuple(wanted)
    config = SummarizerConfig.from_json(json.loads(Path(args.config).read_text()))
    lm_eval = _load_lm_eval()
    from lm_eval.tasks import TaskManager

    model = ItersumLM(config, model_name="itersum")
    task_manager = TaskManager(include_path=str(TASKS_DIR))
    # E8-D1: per-task simple_evaluate runs — bounds peak memory and isolates
    # a failing task; the payload shape stays the same as a combined run.
    all_results: dict[str, object] = {}
    all_versions: dict[str, object] = {}
    all_samples: dict[str, object] = {}
    for task in tasks:
        outcome = lm_eval.simple_evaluate(
            model=model,
            tasks=[task],
            task_manager=task_manager,
            log_samples=True,
            limit=args.limit,
        )
        all_results.update(outcome.get("results", {}))
        all_versions.update(outcome.get("versions", {}))
        all_samples.update(outcome.get("samples", {}))
    samples = all_samples
    post = postprocess_samples(cast(Any, samples), lang=args.lang, cache_dir=args.cache_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Сериализуемые выборки сохраняются для отдельного скорера RadGraph и
    # построения парных документов (E8-D2).
    (output_dir / "samples.json").write_text(
        json.dumps(serializable_samples(cast(Any, samples)), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    # F1-RadGraph вычисляется отдельно (med-env, transformers 4.49) скриптом
    # scripts/score_radgraph.py: локальная задача его не считает (E8-D2).
    radgraph: float | None = None
    if args.radgraph_json:
        payload_radgraph = json.loads(Path(args.radgraph_json).read_text())
        value = payload_radgraph.get("f1_radgraph")
        radgraph = float(value) if isinstance(value, (int, float)) else None

    payload = {
        "generated": datetime.now(timezone.utc).isoformat(),  # noqa: UP017
        "gate": gate.status(),
        "statement": gate.statement,
        "tasks": list(tasks),
        "results": all_results,
        "versions": all_versions,
        "ours": post.metrics,
        "skipped": post.skipped,
        "f1_radgraph": radgraph,
        "f1_radgraph_missing": medical.MIMIC_TASK in tasks and radgraph is None,
    }
    (output_dir / "med_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"gate: {gate.status()} (tasks: {tasks})")
    print(f"f1_radgraph: {radgraph if radgraph is not None else 'missing'}")
    print(f"artifacts: {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
