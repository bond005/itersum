"""H10: автономное исследование выбора энкодера и слоя BERTScore (D6a).

Пакет живёт вне импортов рантайма ``itersum`` и не предполагает сценарий
саммаризации: H10 — отдельное исследование метрики на длинных ответах.
Автономные стадии не требуют сети и весов моделей.
"""

from itersum.evaluation.h10.contracts import MODELS, ConfigRef, parse_config
from itersum.evaluation.h10.pipeline import (
    fixture_check,
    manifest_check,
    run_check_fixture,
    run_check_manifest,
    run_select_manifest,
    select_manifest,
)
from itersum.evaluation.h10.selection import (
    CostInfo,
    evaluate_test,
    pearson,
    select_winners,
)

__all__ = [
    "ConfigRef",
    "CostInfo",
    "MODELS",
    "evaluate_test",
    "fixture_check",
    "manifest_check",
    "parse_config",
    "pearson",
    "run_check_fixture",
    "run_check_manifest",
    "run_select_manifest",
    "select_manifest",
    "select_winners",
]
