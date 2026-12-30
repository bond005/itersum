"""E6: run the English length ladder through ItersumLM (spec v1.4 §9.1).

По задаче на тир → ``simple_evaluate`` с лимитом из E6 (ультра-тир целиком),
штатные результаты и метрики ``ours.*`` сохраняются в каталог артефактов.
Ревизии датасетов берутся из ``data/ladder_config.json``.

Usage:
    python scripts/run_en_ladder.py --config config.json \\
        --ladder-config data/ladder_config.json --output-dir reports/ladder \\
        [--lang en] [--cache-dir ...] [--include-ultra]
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
from itersum.evaluation.ladder import (
    LADDER_ALLOCATION,
    ULTRA_TASK,
    assert_ladder_allocation,
    load_ladder_config,
)
from itersum.evaluation.lm_eval_backend import (
    ItersumLM,
    _load_lm_eval,
    postprocess_samples,
)


def serializable_samples(samples: dict[str, object]) -> dict[str, object]:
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


def run_task(
    lm_eval: Any,
    model: ItersumLM,
    task: str,
    limit: int | None,
    output_dir: Path,
    lang: str,
    cache_dir: str | None,
    include_path: list[str],
    artifact_dir: str | None = None,
) -> dict[str, object]:
    from lm_eval.tasks import TaskManager

    task_manager = TaskManager(include_path=include_path)
    results = lm_eval.simple_evaluate(
        model=model,
        tasks=[task],
        task_manager=task_manager,
        log_samples=True,
        limit=limit,
    )
    samples = results.get("samples", {})
    post = postprocess_samples(samples, lang=lang, cache_dir=cache_dir)
    task_dir = output_dir / (artifact_dir or task)
    task_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "results": results.get("results", {}),
        "versions": results.get("versions", {}),
        "ours": post.metrics,
        "skipped": post.skipped,
    }
    (task_dir / "results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (task_dir / "samples.json").write_text(
        json.dumps(serializable_samples(samples), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="SummarizerConfig JSON (to_json format)")
    parser.add_argument("--ladder-config", required=True, help="pinned dataset revisions JSON")
    parser.add_argument("--output-dir", required=True, help="directory for the artifacts")
    parser.add_argument("--lang", default="en")
    parser.add_argument("--cache-dir", default=None, help="evaluation cache directory")
    parser.add_argument("--include-ultra", action="store_true", help="run the full ultra tier")
    parser.add_argument(
        "--extra-include-dir",
        action="append",
        default=[],
        help="additional lm-eval include_path (appendable)",
    )
    args = parser.parse_args()

    config = SummarizerConfig.from_json(json.loads(Path(args.config).read_text()))
    ladder_config = load_ladder_config(args.ladder_config)
    lm_eval = _load_lm_eval()
    model = ItersumLM(config, model_name="itersum")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    include_path = [str(TASKS_DIR), *args.extra_include_dir]

    summary: dict[str, object] = {
        "generated": datetime.now(timezone.utc).isoformat(),  # noqa: UP017
        "allocation": assert_ladder_allocation(),
        "ultra": args.include_ultra,
        "revisions": ladder_config.revisions,
        "tasks": {},
    }
    run_names: list[str] = []
    for task, limit in LADDER_ALLOCATION.items():
        print(f"[ladder] task {task} (limit={limit}) ...", flush=True)
        payload = run_task(
            lm_eval,
            model,
            task,
            limit,
            output_dir,
            args.lang,
            args.cache_dir,
            include_path,
        )
        summary["tasks"][task] = payload  # type: ignore[index]
        run_names.append(task)
        print(f"[ladder] task {task} done: ours={payload.get('ours', {})}", flush=True)
    if args.include_ultra:
        print(f"[ladder] task {ULTRA_TASK} (full split) ...", flush=True)
        payload = run_task(
            lm_eval,
            model,
            ULTRA_TASK,
            None,
            output_dir,
            args.lang,
            args.cache_dir,
            include_path,
            artifact_dir=f"{ULTRA_TASK}-ultra",
        )
        summary["tasks"][f"{ULTRA_TASK}-ultra"] = payload  # type: ignore[index]
        run_names.append(ULTRA_TASK)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"ladder artifacts: {output_dir} (tasks: {run_names})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
