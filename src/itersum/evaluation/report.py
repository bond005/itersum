"""E9: §9.2 threshold checking (spec v1.4, table 13).

``check_thresholds`` — чистая функция над измеренными числами: матрица
PASS / FAIL / NOT-RUN / BLOCKED / INFO без I/O и без моделей. Ворота релиза
(E9-D2, 25.12.2026): BERTScore-дельта ≥ бейзлайн E1 + 0.01 для обоих языков,
доля выбраковки ≤ 5%, F1-RadGraph ≥ бейзлайн. Пороги ROUGE-2 (0.12 RU /
0.15 EN на GovReport) понижены до информационных строк: значение показывается,
но релиз не блокирует — лексическая метрика не ключевая в силу полисемии
(многовариантность саммаризаций), ключевая — семантическая BERTScore.
"""

from __future__ import annotations

from dataclasses import dataclass

PASS = "PASS"
FAIL = "FAIL"
NOT_RUN = "NOT-RUN"
BLOCKED = "BLOCKED"
INFO = "INFO"

RU_ROUGE2_THRESHOLD = 0.12
EN_ROUGE2_THRESHOLD = 0.15
BERTSCORE_DELTA_THRESHOLD = 0.01
REJECTION_SHARE_THRESHOLD = 0.05


@dataclass(frozen=True)
class EvaluationInputs:
    """Измеренные числа всех треков для проверки порогов (E9)."""

    ru_rouge2: float | None = None
    en_rouge2: float | None = None
    ru_bertscore: float | None = None
    en_bertscore: float | None = None
    ru_bertscore_baseline: float | None = None
    en_bertscore_baseline: float | None = None
    rejected: int | None = None
    accepted: int | None = None
    radgraph: float | None = None
    radgraph_baseline: float | None = None
    medical_blocked: bool = False


@dataclass(frozen=True)
class ThresholdRow:
    """Одна строка матрицы: ключ, статус, измеренное число и текст порога."""

    key: str
    status: str
    measured: float | None
    threshold: str


@dataclass(frozen=True)
class ThresholdReport:
    """Матрица pass/fail порогов §9.2 (E9)."""

    rows: tuple[ThresholdRow, ...]


def _ge(value: float | None, threshold: float) -> str:
    """PASS когда число измерено и ≥ порога; отсутствие данных — NOT-RUN."""
    if value is None:
        return NOT_RUN
    return PASS if value >= threshold else FAIL


def _info(value: float | None) -> str:
    """Информационная строка (E9-D2): значение показывается, ворот нет."""
    return NOT_RUN if value is None else INFO


def _delta(ours: float | None, baseline: float | None) -> str:
    if ours is None or baseline is None:
        return NOT_RUN
    return PASS if ours - baseline >= BERTSCORE_DELTA_THRESHOLD else FAIL


def _delta_row(
    key: str, ours: float | None, baseline: float | None
) -> ThresholdRow:
    measured = None if ours is None or baseline is None else ours - baseline
    return ThresholdRow(
        key,
        _delta(ours, baseline),
        measured,
        f">= baseline + {BERTSCORE_DELTA_THRESHOLD}",
    )


def check_thresholds(inputs: EvaluationInputs) -> ThresholdReport:
    """Проверить пороги таблицы 13 по измеренным числам (E9-D1)."""
    if inputs.rejected is None or inputs.accepted is None:
        rejection_status = NOT_RUN
        rejection_share: float | None = None
    else:
        rejection_share = inputs.rejected / (inputs.rejected + inputs.accepted)
        rejection_status = (
            PASS if rejection_share <= REJECTION_SHARE_THRESHOLD else FAIL
        )
    if inputs.medical_blocked:
        radgraph_status = BLOCKED
    elif inputs.radgraph is None or inputs.radgraph_baseline is None:
        radgraph_status = NOT_RUN
    else:
        radgraph_status = PASS if inputs.radgraph >= inputs.radgraph_baseline else FAIL
    rows = (
        ThresholdRow(
            "ru.rouge-2",
            _info(inputs.ru_rouge2),
            inputs.ru_rouge2,
            f"info: reference >= {RU_ROUGE2_THRESHOLD}",
        ),
        ThresholdRow(
            "en.rouge-2",
            _info(inputs.en_rouge2),
            inputs.en_rouge2,
            f"info: reference >= {EN_ROUGE2_THRESHOLD} (GovReport)",
        ),
        _delta_row("ru.bertscore-delta", inputs.ru_bertscore, inputs.ru_bertscore_baseline),
        _delta_row("en.bertscore-delta", inputs.en_bertscore, inputs.en_bertscore_baseline),
        ThresholdRow(
            "rejection",
            rejection_status,
            rejection_share,
            f"<= {REJECTION_SHARE_THRESHOLD}",
        ),
        ThresholdRow("radgraph", radgraph_status, inputs.radgraph, ">= baseline"),
    )
    return ThresholdReport(rows=rows)


def render_report(report: ThresholdReport) -> str:
    """Markdown-таблица матрицы порогов (E9)."""
    lines = [
        "# E9: §9.2 acceptance thresholds",
        "",
        "| check | status | measured | threshold |",
        "|---|---|---|---|",
    ]
    for row in report.rows:
        measured = "-" if row.measured is None else f"{row.measured:.4f}"
        lines.append(f"| {row.key} | {row.status} | {measured} | {row.threshold} |")
    return "\n".join(lines) + "\n"
