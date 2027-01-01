"""H10-D5a: планы сторон (full/window/prefix) и жадный F1 на NumPy.

Планирование переиспользует публичные помощники ``itersum.evaluation.windows``
(``chunk_spans``/``dedup_provenance``/``side_plan`` — правила E3-D5 и H9-D2:
510 содержательных токенов, шаг 460, центральность перекрытия с ничьей в
пользу раннего окна). Матчинг — жадные максимумы косинусов из статьи
1904.09675 на чистом NumPy, чтобы офлайн-сюита не импортировала torch;
torch-реализация windows.py остаётся эталоном H9 (согласие в пределах 1e−4
проверяют модельные тесты). Обрамляющие строки — цели матчинга с нулевым
весом в агрегации. Пустые стороны и переполнение full отклоняются исключениями;
этап score превращает их в статусы excluded/overflow.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, cast

import numpy as np

from itersum.evaluation.windows import chunk_spans, dedup_provenance, side_plan

# Окно 512 позиций ВКЛЮЧАЯ обрамление: 510 содержательных + CLS/SEP у всех
# шести токенизаторов D5a. Если спецтокенов другое число — бюджет содержимого
# пересчитывается (512 − specials) и фиксируется в отчёте (H10-execution D5a).
WINDOW_CAP = 512
CONTENT_BUDGET = 510
OVERLAP = 50
MODES = ("full", "window", "prefix")


class MatchError(ValueError):
    """Ошибка матчинга H10-D5a (пустая сторона, переполнение, неверный режим)."""


class EmptySideError(MatchError):
    """Сторона без содержательных токенов — исключается до вызова модели."""


class SideOverflowError(MatchError):
    """Сторона full не помещается в лимит вместе с обрамлением (D5a overflow)."""


class Adapter(Protocol):
    """Интерфейс адаптера D5a, используемый матчингом (H10-d6a-scoring)."""

    @property
    def max_length(self) -> int: ...

    @property
    def tokenizer(self) -> Any: ...

    @property
    def special_token_count(self) -> int: ...

    def tokenize(self, text: str) -> list[int]: ...

    def hidden_states(
        self, chunk_ids: Sequence[Sequence[int]]
    ) -> np.ndarray[Any, Any]: ...


def window_budget(specials: int) -> int:
    """Бюджет содержательных токенов окна: ``512 − specials`` (H10-D5a).

    У всех шести токенизаторов D5a specials = 2 → 510; другое число
    пересчитывает бюджет (допустимо, фиксируется в отчёте).
    """
    if (
        not isinstance(specials, int)
        or isinstance(specials, bool)
        or not 0 <= specials < WINDOW_CAP
    ):
        raise ValueError(
            f"specials {specials!r} must be an integer in [0, {WINDOW_CAP}) (H10-D5a)"
        )
    return WINDOW_CAP - specials


def spans_for(
    length: int, mode: str, *, limit: int, specials: int
) -> list[tuple[int, int]]:
    """Полупромежутки чанков стороны по режиму (H10-D5a).

    ``full``: один промежуток на всю сторону; ``length + specials > limit`` —
    SideOverflowError (без оконного запасного пути). ``window``: свыше 512
    позиций — 510 содержательных токенов с шагом 460. ``prefix``: только
    первые 510 содержательных токенов. Пустая сторона — ноль промежутков.
    """
    if mode == "full":
        if length + specials > limit:
            raise SideOverflowError(
                f"full mode: {length} content + {specials} special tokens "
                f"exceed the limit {limit} (H10-D5a overflow)"
            )
        return [(0, length)] if length else []
    if mode == "window":
        budget = window_budget(specials)
        return chunk_spans(length, budget, budget - OVERLAP)
    if mode == "prefix":
        budget = window_budget(specials)
        return [(0, min(length, budget))] if length else []
    raise ValueError(f"unknown mode {mode!r}; expected one of {MODES} (H10-D5a)")


def plan_side(
    adapter: Adapter,
    text: str,
    mode: str,
    *,
    limit: int | None = None,
) -> tuple[list[int], list[list[int]], list[tuple[int, int]]]:
    """Токенизировать сторону и собрать ``(ids, chunks, plan)`` (H10-D5a).

    ``plan`` — строки стороны по порядку: CLS первого чанка, содержательные
    позиции (дедуплицированные, каждая ровно один раз), SEP последнего чанка.
    Пустая сторона — EmptySideError.
    """
    content_ids = list(adapter.tokenize(text))
    if not content_ids:
        raise EmptySideError("empty side has no content tokens (H10-D5a)")
    specials = int(adapter.special_token_count)
    effective_limit = adapter.max_length if limit is None else limit
    spans = spans_for(len(content_ids), mode, limit=effective_limit, specials=specials)
    if mode == "prefix":
        # Префикс обрезает сторону: промежутки не покрывают хвост, поэтому
        # провенанс и сборка работают только с вошедшей частью (D5a).
        content_ids = content_ids[: spans[0][1]]
    provenance = dedup_provenance(len(content_ids), spans)
    chunks, plan = side_plan(content_ids, spans, provenance, adapter.tokenizer)
    return content_ids, chunks, plan


def _encode_rows(
    adapter: Adapter,
    chunks: Sequence[Sequence[int]],
    plan: Sequence[tuple[int, int]],
) -> np.ndarray[Any, Any]:
    """Векторы строк стороны в FP32 из одного вызова ``hidden_states``."""
    hidden = np.asarray(adapter.hidden_states(chunks), dtype=np.float32)
    return cast(
        np.ndarray[Any, Any],
        np.stack([hidden[chunk_index, row] for chunk_index, row in plan]),
    )


def greedy_f1(
    candidate_rows: np.ndarray[Any, Any],
    reference_rows: np.ndarray[Any, Any],
    candidate_weights: Sequence[float],
    reference_weights: Sequence[float],
    block_rows: int | None = None,
) -> tuple[float, float, float]:
    """Сырые P, R, F1 жадным матчингом 1904.09675 на NumPy (H10-D5a).

    Строки L2-нормализуются в FP32 (нулевые остаются нулевыми). Веса: 1 у
    содержательных токенов, 0 у обрамления — обрамление остаётся целью
    матчинга, но не входит в агрегацию. ``block_rows`` включает блочные
    глобальные максимумы — результат совпадает с плотным. Нулевой знаменатель
    или неконечный результат возвращают NaN — этап помечает ячейку ``failed``
    с причиной ``nonfinite`` (D5a: без молчаливой подмены нулём).
    """
    candidate = _normalize(np.asarray(candidate_rows, dtype=np.float32))
    reference = _normalize(np.asarray(reference_rows, dtype=np.float32))
    candidate_weights_np = np.asarray(candidate_weights, dtype=np.float32)
    reference_weights_np = np.asarray(reference_weights, dtype=np.float32)
    if candidate.shape[0] != candidate_weights_np.shape[0]:
        raise ValueError("candidate row/weight count mismatch (H10-D5a)")
    if reference.shape[0] != reference_weights_np.shape[0]:
        raise ValueError("reference row/weight count mismatch (H10-D5a)")
    if float(candidate_weights_np.sum()) <= 0.0 or float(reference_weights_np.sum()) <= 0.0:
        raise ValueError("greedy matching needs nonzero aggregation weights (H10-D5a)")

    candidate_max, reference_max = _maxima(candidate, reference, block_rows)
    precision = float((candidate_max * candidate_weights_np).sum() / candidate_weights_np.sum())
    recall = float((reference_max * reference_weights_np).sum() / reference_weights_np.sum())
    if precision + recall == 0.0:
        f1 = float("nan")  # нулевой знаменатель — флаг для расследования (D5a)
    else:
        f1 = 2.0 * precision * recall / (precision + recall)
    return precision, recall, f1


def _normalize(rows: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """L2-нормализация строк в FP32; нулевые строки остаются нулевыми."""
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    safe = np.where(norms > 0.0, norms, 1.0)
    return cast(np.ndarray[Any, Any], rows / safe)


def _maxima(
    candidate: np.ndarray[Any, Any],
    reference: np.ndarray[Any, Any],
    block_rows: int | None,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Глобальные максимумы строк и столбцов матрицы косинусов (H10-D5a)."""
    candidate_count = candidate.shape[0]
    reference_count = reference.shape[0]
    if block_rows is None or (candidate_count <= block_rows and reference_count <= block_rows):
        similarity = candidate @ reference.T
        return similarity.max(axis=1), similarity.max(axis=0)
    candidate_max = np.full(candidate_count, -np.inf, dtype=np.float32)
    reference_max = np.full(reference_count, -np.inf, dtype=np.float32)
    for row_start in range(0, candidate_count, block_rows):
        block = candidate[row_start : row_start + block_rows]
        row_max = np.full(block.shape[0], -np.inf, dtype=np.float32)
        for column_start in range(0, reference_count, block_rows):
            columns = reference[column_start : column_start + block_rows]
            similarity = block @ columns.T
            row_max = np.maximum(row_max, similarity.max(axis=1))
            reference_max[column_start : column_start + block_rows] = np.maximum(
                reference_max[column_start : column_start + block_rows],
                similarity.max(axis=0),
            )
        candidate_max[row_start : row_start + block_rows] = row_max
    return candidate_max, reference_max


def match_pair(
    candidate: str,
    reference: str,
    adapter: Adapter,
    mode: str,
    *,
    limit: int | None = None,
    block_rows: int | None = None,
) -> tuple[float, float, float]:
    """Сырые (P, R, F1) пары текстов для одного режима (H10-D5a).

    Пустые стороны — EmptySideError, переполнение full — SideOverflowError,
    неизвестный режим — ValueError; этап score превращает их в статусы ячеек.
    """
    _, candidate_chunks, candidate_plan = plan_side(adapter, candidate, mode, limit=limit)
    _, reference_chunks, reference_plan = plan_side(adapter, reference, mode, limit=limit)
    candidate_rows = _encode_rows(adapter, candidate_chunks, candidate_plan)
    reference_rows = _encode_rows(adapter, reference_chunks, reference_plan)
    candidate_weights = [0.0] + [1.0] * (len(candidate_plan) - 2) + [0.0]
    reference_weights = [0.0] + [1.0] * (len(reference_plan) - 2) + [0.0]
    return greedy_f1(
        candidate_rows,
        reference_rows,
        candidate_weights,
        reference_weights,
        block_rows=block_rows,
    )
