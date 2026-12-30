"""E8: medical track gate and task set (spec v1.4 §9.1, table 11).

Ворота прав: до любого доступа к производным MIMIC данным сверяются условия
PhysioNet DUA и зеркала; без подтверждённого разрешения трек помечается
заблокированным, а ``mimic_repsum`` не скачивается.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

MED_TASKS = (
    "mimic_repsum_local",
    "mts_dialog",
    "meqsum",
    "mediqa_qa2019",
    "meddialog_qsumm",
)
# Локальная реплика закреплённой задачи (E8-D2): radgraph 0.1.18 несовместим
# с transformers 5.x основного окружения; F1-RadGraph вычисляется отдельно
# скриптом scripts/score_radgraph.py в med-env.
MIMIC_TASK = "mimic_repsum_local"


@dataclass(frozen=True)
class MedicalGate:
    """Состояние ворот прав медицинского трека (E8-D1)."""

    permission_verified: bool
    allow_mimic: bool
    statement: str = ""

    def status(self) -> str:
        """'allowed' только при подтверждённом разрешении и явном флаге."""
        return "allowed" if self.permission_verified and self.allow_mimic else "blocked"


def tasks_for_gate(gate: MedicalGate) -> tuple[str, ...]:
    """Задачи, доступные при текущем состоянии ворот (E8-D1).

    Без разрешения MIMIC-задача исключается; остальные задачи с открытыми
    данными выполняются всегда.
    """
    if gate.status() == "allowed":
        return MED_TASKS
    return tuple(task for task in MED_TASKS if task != MIMIC_TASK)


def extract_radgraph(results: Mapping[str, Any], key: str | None = None) -> float | None:
    """Достать F1-RadGraph из штатных результатов mimic_repsum (E8-D3).

    Точное имя ключа фиксируется при первом прогоне; до этого ищется ключ,
    содержащий 'radgraph' (регистронезависимо). Отсутствие метрики — ``None``
    (счётчик отсутствий в отчёте), а не исключение.
    """
    if key is not None:
        value = results.get(key)
        return float(value) if isinstance(value, (int, float)) else None
    for name, value in results.items():
        if "radgraph" in str(name).lower() and isinstance(value, (int, float)):
            return float(value)
    return None
