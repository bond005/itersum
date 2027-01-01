"""H10-D5b: Pearson correlation, configuration selection and test contrasts.

Подбор максимизирует ``r(F1, target)`` отдельно среди современных и прежних
конфигураций; лучший среди всех записывается дополнительно (D5b.2). Постоянный
столбец даёт ``undefined`` и никогда не побеждает. Правило ничьих: меньшая
p95-задержка, затем меньшая пиковая память, затем лексикографически
``(model, revision, layer, mode)``. Полная точность сохраняется до вывода.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from itersum.evaluation.h10.contracts import MODELS, ConfigRef, config_id, parse_config
from itersum.evaluation.h10.errors import InvalidInputError, NoEligibleChoiceError

TIE_EPSILON = 1e-12
# Рабочее допущение D1 (H10-natural-answers §Observations): δ=0,02 до
# утверждения в D6a; для примера влияет только на решения gain_supported/ruled_out.
FIXTURE_DELTA = 0.02


def pearson(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Знаковый Пирсон; несовпадение длин — ошибка, постоянный столбец — None.

    Онлайн-обновление средних и сумм квадратов (Welford/Chan): для постоянного
    столбца суммы точно равны нулю, а корреляция численно устойчива.
    """
    if len(x) != len(y):
        raise ValueError("pearson length mismatch")
    n = len(x)
    if n < 2:
        return None
    mean_x = 0.0
    mean_y = 0.0
    m2_x = 0.0
    m2_y = 0.0
    co_m2 = 0.0
    for count, (xi, yi) in enumerate(zip(x, y, strict=True), 1):
        dx = xi - mean_x
        mean_x += dx / count
        dy = yi - mean_y
        mean_y += dy / count
        m2_x += dx * (xi - mean_x)
        m2_y += dy * (yi - mean_y)
        co_m2 += dx * (yi - mean_y)
    if m2_x == 0.0 or m2_y == 0.0:
        return None
    return co_m2 / math.sqrt(m2_x * m2_y)


@dataclass(frozen=True)
class CostInfo:
    """Измеренная стоимость конфигурации для правила ничьих (D5b.2)."""

    p95_latency_ms: float | None = None
    peak_bytes: int | None = None


@dataclass(frozen=True)
class SelectionResult:
    """Победители подбора и корреляции всех конфигураций на одном сплите."""

    modern: ConfigRef | None
    legacy: ConfigRef | None
    overall: ConfigRef | None
    r: dict[str, float | None]
    undefined: tuple[str, ...]
    n_items: int


def _lex_key(ref: ConfigRef) -> tuple[str, str, int, str]:
    return (ref.model_id, ref.revision, ref.layer, ref.mode)


def _latency_or_inf(cost: CostInfo | None) -> float:
    if cost is None or cost.p95_latency_ms is None:
        return math.inf
    return float(cost.p95_latency_ms)


def _peak_or_inf(cost: CostInfo | None) -> float:
    if cost is None or cost.peak_bytes is None:
        return math.inf
    return float(cost.peak_bytes)


def _prefer(candidate: ConfigRef, current: ConfigRef, costs: Mapping[str, CostInfo]) -> bool:
    cand_cost = costs.get(config_id(candidate))
    curr_cost = costs.get(config_id(current))
    cand_latency = _latency_or_inf(cand_cost)
    curr_latency = _latency_or_inf(curr_cost)
    if cand_latency != curr_latency:
        return cand_latency < curr_latency
    cand_peak = _peak_or_inf(cand_cost)
    curr_peak = _peak_or_inf(curr_cost)
    if cand_peak != curr_peak:
        return cand_peak < curr_peak
    return _lex_key(candidate) < _lex_key(current)


def select_winners(
    configs: Sequence[ConfigRef],
    targets: Mapping[str, float],
    scores: Mapping[str, Mapping[str, float]],
    costs: Mapping[str, CostInfo] | None = None,
) -> SelectionResult:
    """Подбор победителей на одном сплите по максимуму ``r`` (D5b.2).

    Неполная матрица (нет конфигурации или оценки) — ошибка; все столбцы
    постоянны — NoEligibleChoiceError (код 5).
    """
    items = sorted(targets)
    if not items:
        raise NoEligibleChoiceError("no items for selection (H10-D5b)")
    columns: dict[str, list[float]] = {}
    for ref in configs:
        cid = config_id(ref)
        values = scores.get(cid)
        if values is None:
            raise ValueError(f"incomplete matrix: missing configuration {cid}")
        column: list[float] = []
        for item in items:
            if item not in values:
                raise ValueError(f"incomplete matrix: missing score for {item!r} in {cid}")
            column.append(values[item])
        columns[cid] = column
    return _select(
        configs, [(item, targets[item]) for item in items], columns, costs or {}
    )


def select_winners_rows(
    configs: Sequence[ConfigRef],
    rows: Sequence[tuple[str, float, Mapping[str, float]]],
    costs: Mapping[str, CostInfo] | None = None,
) -> SelectionResult:
    """Подбор победителей по списку строк с кратностями (D5b.6).

    Строки одной группы, попавшей в розыгрыш несколько раз, повторяются —
    взвешенная корреляция учитывает кратности; повторный выбор на test
    запрещён вызывающим. Неполная строка (нет конфигурации или оценки) —
    ошибка; без допустимых строк — NoEligibleChoiceError.
    """
    if not rows:
        raise NoEligibleChoiceError("no rows for selection (H10-D5b)")
    columns: dict[str, list[float]] = {}
    for ref in configs:
        cid = config_id(ref)
        values: list[float] = []
        for item, _, row_scores in rows:
            if cid not in row_scores:
                raise ValueError(f"incomplete matrix: missing score for {item!r} in {cid}")
            values.append(row_scores[cid])
        columns[cid] = values
    return _select(configs, [(item, target) for item, target, _ in rows], columns, costs or {})


def _select(
    configs: Sequence[ConfigRef],
    items: Sequence[tuple[str, float]],
    columns: Mapping[str, Sequence[float]],
    cost_map: Mapping[str, CostInfo],
) -> SelectionResult:
    """Общий подбор: корреляции Пирсона и правило ничьих (D5b.2)."""
    correlations: dict[str, float | None] = {}
    undefined: list[str] = []
    targets = [target for _, target in items]
    for ref in configs:
        cid = config_id(ref)
        correlations[cid] = pearson(targets, list(columns[cid]))
        if correlations[cid] is None:
            undefined.append(cid)

    def best(candidates: Sequence[ConfigRef]) -> ConfigRef | None:
        winner: ConfigRef | None = None
        winner_r = -math.inf
        for ref in candidates:
            value = correlations[config_id(ref)]
            if value is None:
                continue
            if value > winner_r + TIE_EPSILON:
                winner = ref
                winner_r = value
            elif (
                winner is not None
                and abs(value - winner_r) <= TIE_EPSILON
                and _prefer(ref, winner, cost_map)
            ):
                winner = ref
        return winner

    modern = best([ref for ref in configs if ref.modern])
    legacy = best([ref for ref in configs if not ref.modern])
    overall = best(list(configs))
    if overall is None:
        raise NoEligibleChoiceError("no configuration with a defined correlation (H10-D5b)")
    return SelectionResult(
        modern=modern,
        legacy=legacy,
        overall=overall,
        r=correlations,
        undefined=tuple(sorted(undefined)),
        n_items=len(items),
    )


def fixed_layer_correlations(result: SelectionResult) -> dict[str, float | None]:
    """r закреплённых слоёв D5a среди посчитанных конфигураций (D5b.2).

    Фиксированные слои (mbert 6/9, xlmr 6, mnli 19, rosberta 20) сравниваются
    с победителем; возвращаются их корреляции из результата подбора
    (только режим ``window``).
    """
    fixed: dict[str, float | None] = {}
    for cid, value in result.r.items():
        try:
            ref = parse_config(cid)
        except InvalidInputError:
            continue
        if ref.mode == "window" and ref.layer in MODELS[ref.key].fixed:
            fixed[cid] = value
    return dict(sorted(fixed.items()))


def _correlation_by_id(
    cid: str | None,
    targets: Mapping[str, float],
    scores: Mapping[str, Mapping[str, float]],
) -> float | None:
    if cid is None or cid not in scores:
        return None
    values = scores[cid]
    items = sorted(targets)
    if any(item not in values for item in items):
        return None
    return pearson([targets[item] for item in items], [values[item] for item in items])


@dataclass(frozen=True)
class Contrasts:
    """Корреляции замороженных конфигураций на тесте и контрасты D1."""

    r_modern: float | None
    r_legacy: float | None
    r_window: float | None
    r_prefix: float | None
    contrasts: dict[str, float | None]
    undefined: str | None
    reasons: dict[str, str]
    decisions: dict[str, str]
    confirmatory: bool


def decide(value: float | None, delta: float) -> str:
    """Решение контраста при точечной оценке (только для примера D6a)."""
    if value is None:
        return "undefined"
    return "gain_supported" if value > delta else "gain_ruled_out"


def evaluate_test(
    targets: Mapping[str, float],
    scores: Mapping[str, Mapping[str, float]],
    modern: ConfigRef | None,
    legacy: ConfigRef | None,
    delta: float = FIXTURE_DELTA,
) -> Contrasts:
    """Оценка замороженного выбора на тесте: r и контрасты H1–H3 (D5b.3).

    ``W(M)`` и ``T(M)`` — режимы ``window`` и ``prefix`` победившей современной
    модели и слоя. Постоянный операнд делает контраст неопределённым с причиной
    ``constant_<mode>``; отсутствующий — ``missing_<mode>``.
    """
    modern_id = config_id(modern) if modern is not None else None
    legacy_id = config_id(legacy) if legacy is not None else None
    window_id = f"{modern.key}:{modern.layer}:window" if modern is not None else None
    prefix_id = f"{modern.key}:{modern.layer}:prefix" if modern is not None else None
    modern_missing = modern_id is not None and modern_id not in scores
    legacy_missing = legacy_id is not None and legacy_id not in scores
    window_missing = window_id is not None and window_id not in scores
    prefix_missing = prefix_id is not None and prefix_id not in scores
    r_modern = _correlation_by_id(modern_id, targets, scores)
    r_legacy = _correlation_by_id(legacy_id, targets, scores)
    r_window = _correlation_by_id(window_id, targets, scores)
    r_prefix = _correlation_by_id(prefix_id, targets, scores)

    h1 = r_modern - r_legacy if r_modern is not None and r_legacy is not None else None
    h2 = r_modern - r_window if r_modern is not None and r_window is not None else None
    h3 = r_window - r_prefix if r_window is not None and r_prefix is not None else None

    reasons: dict[str, str] = {}
    if modern is None:
        reasons["H1"] = "no_modern_winner"
    elif modern_missing:
        reasons["H1"] = "missing_full"
    elif r_modern is None:
        reasons["H1"] = f"constant_{modern.mode}"
    elif legacy is None:
        reasons["H1"] = "no_legacy_winner"
    elif legacy_missing:
        reasons["H1"] = f"missing_{legacy.mode}"
    elif r_legacy is None:
        reasons["H1"] = f"constant_{legacy.mode}"
    if modern is None:
        reasons["H2"] = "no_modern_winner"
    elif modern_missing:
        reasons["H2"] = "missing_full"
    elif r_modern is None:
        reasons["H2"] = f"constant_{modern.mode}"
    elif window_missing:
        reasons["H2"] = "missing_window"
    elif r_window is None:
        reasons["H2"] = "constant_window"
    if modern is None:
        reasons["H3"] = "no_modern_winner"
    elif window_missing:
        reasons["H3"] = "missing_window"
    elif r_window is None:
        reasons["H3"] = "constant_window"
    elif prefix_missing:
        reasons["H3"] = "missing_prefix"
    elif r_prefix is None:
        reasons["H3"] = "constant_prefix"

    undefined = next((reasons[h] for h in ("H1", "H2", "H3") if h in reasons), None)
    decisions = {
        "H1": decide(h1, delta),
        "H2": decide(h2, delta),
        "H3": decide(h3, delta),
    }
    confirmatory = h1 is not None and h1 > delta and h2 is not None and h2 > delta
    return Contrasts(
        r_modern=r_modern,
        r_legacy=r_legacy,
        r_window=r_window,
        r_prefix=r_prefix,
        contrasts={"H1": h1, "H2": h2, "H3": h3},
        undefined=undefined,
        reasons=reasons,
        decisions=decisions,
        confirmatory=confirmatory,
    )
