"""Rank-quality diagnostics of a student on the test split (F1-D19).

Скалярный ρ Спирмена смешивает безобидные ошибки на near-ties (Δp < 0.1) с
систематическими ошибками на парах, где учитель видит реальную разницу.
Модуль добавляет к стенду F2 задачно-согласованные метрики:

1. Точность упорядочивания пар по бакетам зазора |Δp| учителя — полка в
   середине зазора сигнализирует о нехватке ёмкости, а не о шуме.
2. Монте-Карло симуляция выбора из групп кандидатов (K=4/8): top-1,
   попадание в топ-2 учителя и доля выбора худшего при разбросе ≥ 0.3.

Метрики диагностические: не влияют на вердикт PASS/FAIL (F1-D19). Модуль
офлайн (только numpy, без загрузки модели) и детерминирован при фиксированных
seed. Парная статистика считается чанковым numpy: 12 304 записи → ~75 млн пар.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from itersum.exceptions import InvalidConfigError

GAP_BUCKETS: tuple[tuple[float, float], ...] = (
    (0.00, 0.05),
    (0.05, 0.10),
    (0.10, 0.20),
    (0.20, 0.30),
    (0.30, 0.40),
    (0.40, 0.60),
    (0.60, 0.80),
    (0.80, 1.00),
)

SUMMARY_SOURCES = frozenset({"summaries", "llm_summaries"})
SIM_SEED: int = 20261227
SIM_TRIALS: int = 100_000
GROUP_SIZES: tuple[int, ...] = (4, 8)
SPREAD_FLOOR: float = 0.3
CHUNK_SIZE: int = 1500


@dataclass(frozen=True)
class OrderingStats:
    """Статистика одного бакета зазора |Δp| (F1-D19)."""

    n_pairs: int
    accuracy: float | None  # None для пустого бакета
    student_ties: int


@dataclass(frozen=True)
class GroupStats:
    """Статистика симуляции групп кандидатов одного размера K (F1-D19)."""

    top1: float
    in_top2: float
    worst_pick_spread: float
    spread_groups: int


@dataclass(frozen=True)
class RankReport:
    """Полный ранговый отчёт диагностики (F1-D19)."""

    ordering: dict[str, OrderingStats]
    groups: dict[int, GroupStats]


def _validated_vectors(
    teacher_p: list[float], student_scores: list[float]
) -> tuple[np.ndarray, np.ndarray]:
    if not teacher_p or not student_scores:
        raise InvalidConfigError("rank_eval: inputs must be non-empty")
    if len(teacher_p) != len(student_scores):
        raise InvalidConfigError(
            f"rank_eval: vectors must have equal length, "
            f"got {len(teacher_p)} and {len(student_scores)}"
        )
    return np.asarray(teacher_p, dtype=float), np.asarray(student_scores, dtype=float)


def gap_ordering(
    teacher_p: list[float],
    student_scores: list[float],
    chunk_size: int = CHUNK_SIZE,
) -> dict[str, OrderingStats]:
    """Точность упорядочивания пар по бакетам зазора |Δp| (F1-D19).

    Пара «правильна», когда разность скоров студента имеет тот же знак, что и
    разность вероятностей учителя. Пары с точно равным p учителя исключаются
    (неопределённый порядок); связки скора студента считаются ошибками и
    учитываются отдельно (изотоническая калибровка не может инвертировать
    порядок — только сплющить его в связки).
    """
    p, s = _validated_vectors(teacher_p, student_scores)
    n = len(p)
    correct = np.zeros(len(GAP_BUCKETS), dtype=np.int64)
    total = np.zeros(len(GAP_BUCKETS), dtype=np.int64)
    ties = np.zeros(len(GAP_BUCKETS), dtype=np.int64)
    chunk_size = max(1, int(chunk_size))
    for start in range(0, max(n - 1, 0), chunk_size):
        stop = min(n, start + chunk_size)
        dp_full = p[start:stop, None] - p[None, :]
        ds_full = s[start:stop, None] - s[None, :]
        # пары (i, j) считаются один раз — в чанке, содержащем i, при j > i
        rows = np.arange(start, stop)[:, None]
        cols = np.arange(n)[None, :]
        mask = cols > rows
        dp = dp_full[mask]
        ds = ds_full[mask]
        defined = dp != 0.0
        dp, ds = dp[defined], ds[defined]
        gap = np.abs(dp)
        same = ((dp > 0.0) & (ds > 0.0)) | ((dp < 0.0) & (ds < 0.0))
        student_tie = ds == 0.0
        for index, (lo, hi) in enumerate(GAP_BUCKETS):
            in_bucket = (
                gap >= lo if index == len(GAP_BUCKETS) - 1 else (gap >= lo) & (gap < hi)
            )
            total[index] += int(in_bucket.sum())
            correct[index] += int((same & in_bucket).sum())
            ties[index] += int((student_tie & in_bucket).sum())
    report: dict[str, OrderingStats] = {}
    for index, (lo, hi) in enumerate(GAP_BUCKETS):
        label = f"{lo:.2f}-{hi:.2f}"
        report[label] = OrderingStats(
            n_pairs=int(total[index]),
            accuracy=float(correct[index] / total[index]) if total[index] else None,
            student_ties=int(ties[index]),
        )
    return report


def group_simulation(
    teacher_p: list[float],
    student_scores: list[float],
    is_summary: list[bool],
    trials: int = SIM_TRIALS,
) -> dict[int, GroupStats]:
    """Монте-Карло выбор лучшего кандидата из случайных групп (F1-D19).

    Группы K ∈ GROUP_SIZES саммари (is_summary=True) сэмплируются равномерно
    без возвращения; seed фиксирован (SIM_SEED). ``worst_pick_spread``
    считается только на группах с разбросом p учителя ≥ SPREAD_FLOOR — там,
    где «очень плохое» и «очень хорошее» присутствуют одновременно.
    """
    p, s = _validated_vectors(teacher_p, student_scores)
    if len(is_summary) != len(p):
        raise InvalidConfigError(
            f"rank_eval: is_summary length {len(is_summary)} != {len(p)}"
        )
    summary_idx = np.flatnonzero(np.asarray(is_summary, dtype=bool))
    needed = max(GROUP_SIZES)
    if len(summary_idx) < needed:
        raise InvalidConfigError(
            f"rank_eval: group simulation needs at least {needed} summary records, "
            f"got {len(summary_idx)}"
        )
    p_sum = p[summary_idx]
    s_sum = s[summary_idx]
    rng = np.random.default_rng(SIM_SEED)
    report: dict[int, GroupStats] = {}
    for k in GROUP_SIZES:
        top1 = 0
        in_top2 = 0
        worst = 0
        spread_groups = 0
        for _ in range(trials):
            idx = rng.choice(len(p_sum), size=k, replace=False)
            pp = p_sum[idx]
            ss = s_sum[idx]
            pick = int(np.argmax(ss))
            if pick == int(np.argmax(pp)):
                top1 += 1
            order = np.argsort(-pp, kind="stable")
            if int(np.flatnonzero(order == pick)[0]) < 2:
                in_top2 += 1
            if float(pp.max() - pp.min()) >= SPREAD_FLOOR:
                spread_groups += 1
                if pick == int(np.argmin(pp)):
                    worst += 1
        report[k] = GroupStats(
            top1=top1 / trials,
            in_top2=in_top2 / trials,
            worst_pick_spread=worst / spread_groups if spread_groups else 0.0,
            spread_groups=spread_groups,
        )
    return report


def evaluate_ranking(
    teacher_p: list[float],
    student_scores: list[float],
    is_summary: list[bool],
    trials: int = SIM_TRIALS,
    chunk_size: int = CHUNK_SIZE,
) -> RankReport:
    """Полный ранговый отчёт: gap-таблица + симуляция групп (F1-D19).

    Записи без источника саммари (все ``is_summary`` ложны — например, сырой
    файл разметки без поля ``source``) получают только gap-таблицу.
    """
    groups: dict[int, GroupStats] = {}
    if any(is_summary):
        groups = group_simulation(teacher_p, student_scores, is_summary, trials=trials)
    return RankReport(
        ordering=gap_ordering(teacher_p, student_scores, chunk_size=chunk_size),
        groups=groups,
    )


def format_report(report: RankReport) -> str:
    """Печатный бланк ранговых диагностик для вывода стенда (F1-D19)."""
    lines = ["=== rank diagnostics (F1-D19, diagnostic only — no verdict impact)"]
    lines.append(f"{'Δp bucket':>12} {'pairs':>10} {'accuracy':>9} {'student_ties':>13}")
    for label, st in report.ordering.items():
        accuracy = "—" if st.accuracy is None else f"{st.accuracy:.4f}"
        lines.append(f"{label:>12} {st.n_pairs:>10} {accuracy:>9} {st.student_ties:>13}")
    if not report.groups:
        lines.append("candidate groups: skipped (no summary-source records)")
    else:
        lines.append("candidate groups (summaries):")
        for k, st in report.groups.items():
            lines.append(
                f"K={k}: top1={st.top1:.4f}  in_top2={st.in_top2:.4f}  "
                f"worst_pick(spread≥{SPREAD_FLOOR:.1f})={st.worst_pick_spread:.4f}  "
                f"(spread groups: {st.spread_groups})"
            )
    return "\n".join(lines)
