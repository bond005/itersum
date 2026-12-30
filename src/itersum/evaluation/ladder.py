"""E6: English length ladder configuration (spec v1.4 §9.1, table 10).

Распределение 50 документов на тир фиксировано: 50 базовый, 20/15/15 средний
(gov_report — опорная задача E9), 50 длинный; ультра-тир идёт целиком без
сэмплирования. Ревизии датасетов фиксируются в ``data/ladder_config.json``
при первом успешном скачивании; без ревизии загрузчик отказывается работать.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from itersum.exceptions import InvalidConfigError

# Task name -> document limit for the sampled tiers (E6-D1: 20/15/15 in the
# medium tier, gov_report being the E9 anchor task). The long tier runs
# InfiniteBench under the include-pack patch name (correct HF split).
# scrolls_govreport is excluded (deviation recorded in PLAN): its dataset is
# script-only and the harness-native Python task is broken on modern
# `datasets` alike.
LADDER_ALLOCATION = {
    "cnn_dailymail": 50,
    "longbench_gov_report": 20,
    "longbench_multi_news": 15,
    "longbench_qmsum": 15,
    "longbook_sum_eng": 50,
}
# Ultra tier: the entire split, referenced through the E5 include-pack patch.
ULTRA_TASK = "longbook_sum_eng"
SEED = 42

# HF datasets the ladder touches; each must be pinned by revision (E6-D3).
LADDER_DATASETS = (
    "abisee/cnn_dailymail",
    "Xnhyacinth/LongBench",
    "tau/scrolls",
    "xinrongzhang2022/InfiniteBench",
)


@dataclass(frozen=True)
class LadderConfig:
    """Зафиксированные ревизии датасетов лестницы (E6)."""

    revisions: dict[str, str]


def load_ladder_config(path: str | os.PathLike[str]) -> LadderConfig:
    """Прочитать ``data/ladder_config.json``; незафиксированные ревизии — ошибка."""
    config_path = Path(path)
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise
    except (OSError, ValueError) as exc:
        raise ValueError(f"corrupt ladder config {config_path}: {exc}") from exc
    revisions = {str(name): str(revision) for name, revision in data.get("revisions", {}).items()}
    missing = [dataset for dataset in LADDER_DATASETS if not revisions.get(dataset)]
    if missing:
        raise InvalidConfigError(
            "ladder config: datasets not pinned by revision "
            f"(pin them at the first successful download): {missing}"
        )
    return LadderConfig(revisions=revisions)


def assert_ladder_allocation() -> dict[str, int]:
    """Распределение документов по задачам — печатается в отчёт (приёмка E6)."""
    return dict(LADDER_ALLOCATION)


def serializable_samples(samples: dict[str, object]) -> dict[str, object]:
    """Оставить только сериализуемые поля выборок harness (PostProcess-объекты
    не проходят json.dumps): doc_id, target, arguments, resps (E6, E8)."""
    keep = ("doc_id", "target", "arguments", "resps")
    cleaned: dict[str, object] = {}
    for task, task_samples in samples.items():
        rows: list[object] = []
        for sample in cast(Any, task_samples):
            if isinstance(sample, dict):
                rows.append({key: sample[key] for key in keep if key in sample})
        cleaned[task] = rows
    return cleaned
