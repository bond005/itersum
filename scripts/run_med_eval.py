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

from itersum.config import SummarizerConfig
from itersum.evaluation import TASKS_DIR
from itersum.evaluation.lm_eval_backend import (
    ItersumLM,
    _load_lm_eval,
    postprocess_samples,
)
from itersum.evaluation.medical import MedicalGate, extract_radgraph, tasks_for_gate


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="SummarizerConfig JSON (to_json format)")
    parser.add_argument("--output-dir", required=True, help="directory for the artifacts")
    parser.add_argument("--allow-mimic", action="store_true", help="permission gate flag (E8-D1)")
    parser.add_argument("--limit", type=int, default=None, help="per-task example limit")
    parser.add_argument("--lang", default="auto")
    parser.add_argument("--cache-dir", default=None, help="evaluation cache directory")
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
    config = SummarizerConfig.from_json(json.loads(Path(args.config).read_text()))
    lm_eval = _load_lm_eval()
    from lm_eval.tasks import TaskManager

    model = ItersumLM(config, model_name="itersum")
    task_manager = TaskManager(include_path=str(TASKS_DIR))
    results = lm_eval.simple_evaluate(
        model=model,
        tasks=list(tasks),
        task_manager=task_manager,
        log_samples=True,
        limit=args.limit,
    )
    samples = results.get("samples", {})
    post = postprocess_samples(samples, lang=args.lang, cache_dir=args.cache_dir)
    mimic_results = results.get("results", {}).get("mimic_repsum", {})
    radgraph = extract_radgraph(mimic_results)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated": datetime.now(timezone.utc).isoformat(),  # noqa: UP017
        "gate": gate.status(),
        "statement": gate.statement,
        "tasks": list(tasks),
        "results": results.get("results", {}),
        "versions": results.get("versions", {}),
        "ours": post.metrics,
        "skipped": post.skipped,
        "f1_radgraph": radgraph,
        "f1_radgraph_missing": "mimic_repsum" in tasks and radgraph is None,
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
