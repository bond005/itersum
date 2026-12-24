"""E1: paired comparison against the truncated single-pass baseline.

Сравнивает полный иерархический прогон с бейзлайном §9.2 — одним проходом по
первым ``usable`` токенам документа, усечённым настроенным токенизатором. Обе
ветки управляются одной замороженной конфигурацией; эталонные саммари никогда
не попадают в генерацию; отчёт содержит строки по каждому ID.
"""

from __future__ import annotations

import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

from itersum.api import summarize_async
from itersum.config import SummarizerConfig
from itersum.evaluation.metrics import compute_metrics
from itersum.infra.tokens import TokenCounter

DEFAULT_METRICS = ("rouge-1", "rouge-2", "rouge-l", "bertscore")
BASELINE_METHOD = "baseline"
ITERSUM_METHOD = "itersum"


@dataclass(frozen=True)
class PairedDocument:
    """Один документ сравнения: ID, текст и эталонное саммари (E1)."""

    id: str
    text: str
    reference: str


@dataclass(frozen=True)
class PairedRow:
    """Строка отчёта: одна ветка одного документа (E1-D5)."""

    id: str
    method: str
    summary: str
    length_tokens: int
    requests: int
    input_tokens: int
    output_tokens: int
    cache_hits: int
    wall_time_s: float
    error: str | None = None


@dataclass(frozen=True)
class PairedReport:
    """Итог сравнения: строки, дельты метрик по ID, исключённые ID (E1)."""

    rows: tuple[PairedRow, ...]
    by_id: dict[str, dict[str, float]]
    excluded_ids: tuple[str, ...]


def _make_counter(config: SummarizerConfig) -> TokenCounter:
    return TokenCounter(
        backend=config.tokenizer.backend,
        tokenizer_name=config.tokenizer.name,
        model_name=config.client.model,
    )


def truncate_first_tokens(text: str, limit: int, counter: TokenCounter) -> str:
    """Первые ``limit`` токенов текста, декодированные обратно (E1-D1)."""
    return counter.truncate(text, limit)


async def _run_arm(
    document: PairedDocument,
    method: str,
    text: str,
    counter: TokenCounter,
    config: SummarizerConfig,
) -> PairedRow:
    started = time.perf_counter()
    try:
        result = await summarize_async(text, config)
    except Exception as exc:  # noqa: BLE001 - сбой ветки не должен ронять прогон
        return PairedRow(
            id=document.id,
            method=method,
            summary="",
            length_tokens=0,
            requests=0,
            input_tokens=0,
            output_tokens=0,
            cache_hits=0,
            wall_time_s=time.perf_counter() - started,
            error=repr(exc),
        )
    return PairedRow(
        id=document.id,
        method=method,
        summary=result.text,
        length_tokens=counter.count(result.text),
        requests=result.usage.requests,
        input_tokens=result.usage.input_tokens,
        output_tokens=result.usage.output_tokens,
        cache_hits=result.usage.cache_hits,
        wall_time_s=time.perf_counter() - started,
    )


async def run_paired(
    documents: Sequence[PairedDocument], config: SummarizerConfig
) -> tuple[PairedRow, ...]:
    """Прогнать обе ветки по всем документам (E1).

    Ветки выполняются последовательно внутри одного цикла событий; бейзлайн —
    ``summarize_async`` над первыми ``usable`` токенами, itersum — над полным
    текстом, с одной и той же конфигурацией.
    """
    counter = _make_counter(config)
    usable = config.payload_usable(counter)
    rows: list[PairedRow] = []
    for document in documents:
        baseline_text = truncate_first_tokens(document.text, usable, counter)
        rows.append(await _run_arm(document, BASELINE_METHOD, baseline_text, counter, config))
        rows.append(await _run_arm(document, ITERSUM_METHOD, document.text, counter, config))
    return tuple(rows)


def compute_deltas(
    rows: Sequence[PairedRow],
    documents: Sequence[PairedDocument],
    lang: str = "auto",
    metrics: Sequence[str] = DEFAULT_METRICS,
    cache_dir: str | os.PathLike[str] | None = None,
) -> PairedReport:
    """Дельта метрик (itersum − бейзлайн) по ID через E2 (E1-D5).

    ID, у которых хотя бы одна ветка упала, попадают в ``excluded_ids`` и не
    участвуют в дельтах; эталоны передаются только метрикам.
    """
    metric_names = tuple(metrics)
    references = {document.id: document.reference for document in documents}
    summaries: dict[tuple[str, str], str] = {
        (row.id, row.method): row.summary for row in rows if row.error is None
    }
    deltas: dict[str, dict[str, float]] = {}
    excluded: list[str] = []
    for document in documents:
        our_summary = summaries.get((document.id, ITERSUM_METHOD))
        baseline_summary = summaries.get((document.id, BASELINE_METHOD))
        if our_summary is None or baseline_summary is None:
            excluded.append(document.id)
            continue
        reference = references[document.id]
        our_metrics = compute_metrics(
            our_summary, reference, lang, metric_names, cache_dir=cache_dir
        )
        baseline_metrics = compute_metrics(
            baseline_summary, reference, lang, metric_names, cache_dir=cache_dir
        )
        deltas[document.id] = {
            name: cast(float, our_metrics[name]) - cast(float, baseline_metrics[name])
            for name in metric_names
        }
    return PairedReport(rows=tuple(rows), by_id=deltas, excluded_ids=tuple(excluded))
