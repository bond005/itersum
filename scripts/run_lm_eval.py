"""E5: run lm-eval tasks through ItersumLM with the include-pack.

Usage:
    python scripts/run_lm_eval.py --config config.json \\
        --tasks cnn_dailymail,longbench_gov_report,longbook_sum_eng \\
        --output-dir reports/ladder [--limit 2] [--lang en]

Сохранённые артефакты: results.json (штатные метрики), samples.json
(предсказания), ours_metrics.json (метрики E2 под пространством имён ours.*).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

from itersum.config import SummarizerConfig
from itersum.evaluation import TASKS_DIR
from itersum.evaluation.lm_eval_backend import (
    ItersumLM,
    _load_lm_eval,
    postprocess_samples,
)


def _serializable_samples(samples: dict[str, object]) -> dict[str, object]:
    """Оставить только сериализуемые поля выборок (PostProcess-объекты
    harness не проходят json.dumps)."""
    keep = ("doc_id", "target", "arguments", "resps")
    cleaned: dict[str, object] = {}
    for task, task_samples in samples.items():
        rows: list[object] = []
        for sample in cast(Any, task_samples):
            if isinstance(sample, dict):
                rows.append({key: sample[key] for key in keep if key in sample})
        cleaned[task] = rows
    return cleaned


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="SummarizerConfig JSON (to_json format)")
    parser.add_argument("--tasks", required=True, help="comma-separated harness task names")
    parser.add_argument("--output-dir", required=True, help="directory for the artifacts")
    parser.add_argument("--limit", type=int, default=None, help="per-task example limit")
    parser.add_argument("--lang", default="auto", help="ru/en/auto (default auto)")
    parser.add_argument("--cache-dir", default=None, help="evaluation cache directory")
    args = parser.parse_args()

    config = SummarizerConfig.from_json(json.loads(Path(args.config).read_text()))
    tasks = [task.strip() for task in args.tasks.split(",") if task.strip()]
    lm_eval = _load_lm_eval()  # понятная ошибка с зафиксированной ревизией harness
    from lm_eval.tasks import TaskManager

    model = ItersumLM(config, model_name="itersum")
    task_manager = TaskManager(include_path=str(TASKS_DIR))

    results = lm_eval.simple_evaluate(
        model=model,
        tasks=tasks,
        task_manager=task_manager,
        log_samples=True,
        limit=args.limit,
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    samples = results.get("samples", {})
    post = postprocess_samples(samples, lang=args.lang, cache_dir=args.cache_dir)
    payload = {
        "results": results.get("results", {}),
        "versions": results.get("versions", {}),
    }
    (output_dir / "results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "samples.json").write_text(
        json.dumps(_serializable_samples(samples), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "ours_metrics.json").write_text(
        json.dumps(
            {"metrics": post.metrics, "skipped": post.skipped}, ensure_ascii=False, indent=2
        ),
        encoding="utf-8",
    )
    print(f"tasks: {sorted(post.metrics)}")
    if post.skipped:
        print(f"skipped examples: {post.skipped}")
    print(
        f"artifacts: {output_dir} "
        f"(generated {datetime.now(timezone.utc).isoformat()})"  # noqa: UP017
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
