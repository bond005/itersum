"""E1: paired comparison against the truncated single-pass baseline.

Сравнивает полный иерархический прогон с бейзлайном §9.2 — одним проходом по
первым ``usable`` токенам документа, усечённым настроенным токенизатором. Обе
ветки управляются одной замороженной конфигурацией; эталонные саммари никогда
не попадают в генерацию; отчёт содержит строки по каждому ID.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from typing import TypedDict, cast

from itersum.api import summarize_async
from itersum.config import SummarizerConfig
from itersum.core.chunker import ChunkPlanner
from itersum.evaluation.metrics import (
    berts_config_hash,
    compute_metrics,
    resolve_berts_config,
)
from itersum.infra.tokens import TokenCounter

DEFAULT_METRICS = ("rouge-1", "rouge-2", "rouge-l", "bertscore")
BASELINE_METHOD = "baseline"
ITERSUM_METHOD = "itersum"


class PreGenerationFields(TypedDict):
    """Поля PairedRow, вычисляемые до генерации (E1-D6)."""

    source_tokens: int
    usable_tokens: int
    length_ratio: float
    processed_source_tokens: int
    chunk_count: int


@dataclass(frozen=True)
class PairedDocument:
    """Один документ сравнения: ID, текст, эталонное саммари и необязательный
    вопрос (E1, E5-D6). Вопрос передаётся обеим веткам отдельно и не входит
    в усекаемое начало текста."""

    id: str
    text: str
    reference: str
    question: str | None = None


@dataclass(frozen=True)
class PairedRow:
    """Строка отчёта: одна ветка одного документа (E1-D5, E1-D6).

    До генерации известны ``source_tokens``, ``usable_tokens``,
    ``length_ratio`` и ``processed_source_tokens`` (объём исходного текста,
    фактически доступный ветке, без повторного учёта перекрытий);
    ``chunk_count`` — исходные фрагменты, ``depth`` — число уровней свёртки
    включая финальный (1 для однократной обработки). Счётчики кандидатов
    собираются по всем уровням. Для упавшей ветки неизвестные поля — None.
    """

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
    source_tokens: int = 0
    usable_tokens: int = 0
    length_ratio: float = 0.0
    processed_source_tokens: int = 0
    chunk_count: int | None = None
    depth: int | None = None
    warnings: tuple[str, ...] = ()
    forced_final: bool | None = None
    input_truncated: bool | None = None
    accepted_candidates: int | None = None
    rejected_candidates: int | None = None


@dataclass(frozen=True)
class PairedReport:
    """Итог сравнения: строки, дельты метрик по ID, исключённые ID (E1).

    ``by_arm`` — полные метрики обеих веток по ключу (id, method);
    ``metrics_hash`` — хеш конфигурации BERTScore, с которой они посчитаны.
    """

    rows: tuple[PairedRow, ...]
    by_id: dict[str, dict[str, float]]
    excluded_ids: tuple[str, ...]
    by_arm: dict[tuple[str, str], dict[str, float]] = field(default_factory=dict)
    metrics_hash: str | None = None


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
    usable = config.payload_usable(counter, question=document.question)
    pre_generation = _pre_generation_fields(document, method, text, counter, config, usable)
    try:
        result = await summarize_async(text, config, question=document.question)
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
            **pre_generation,
        )
    depth = len(result.usage.per_level) or 1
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
        depth=depth,
        warnings=tuple(result.warnings),
        forced_final=result.forced_final,
        input_truncated=result.input_truncated,
        accepted_candidates=result.usage.accepted_candidates,
        rejected_candidates=result.usage.rejected_candidates,
        **pre_generation,
    )


def _pre_generation_fields(
    document: PairedDocument,
    method: str,
    text: str,
    counter: TokenCounter,
    config: SummarizerConfig,
    usable: int,
) -> PreGenerationFields:
    """Поля, известные до генерации: длина источника, бюджет и охват (E1-D6)."""
    source_tokens = counter.count(document.text)
    if method == BASELINE_METHOD:
        processed = min(source_tokens, counter.count(text))
        chunk_count = 1
    else:
        processed = source_tokens  # I3: иерархия покрывает 100% входа
        if source_tokens <= usable:
            chunk_count = 1
        else:
            language = config.resolve_prompt_lang(text)
            planner = ChunkPlanner(counter.count, usable, config.overlap_ratio, language=language)
            chunk_count = len(planner.split(text))
    return {
        "source_tokens": source_tokens,
        "usable_tokens": usable,
        "length_ratio": source_tokens / usable,
        "processed_source_tokens": processed,
        "chunk_count": chunk_count,
    }


async def run_paired(
    documents: Sequence[PairedDocument],
    config: SummarizerConfig,
    completed: Collection[tuple[str, str]] | None = None,
    on_row: Callable[[PairedRow], None] | None = None,
) -> tuple[PairedRow, ...]:
    """Прогнать обе ветки по всем документам (E1).

    Ветки выполняются последовательно внутри одного цикла событий; бейзлайн —
    ``summarize_async`` над первыми ``usable`` токенами, itersum — над полным
    текстом, с одной и той же конфигурацией. Ключи из ``completed`` (E1-D7,
    возобновление) пропускаются: их записи уже лежат в файле результатов.
    ``on_row`` вызывается после каждой готовой записи — построчная
    контрольная точка для длинных запусков.
    """
    skip = completed or frozenset()
    counter = _make_counter(config)
    rows: list[PairedRow] = []
    for document in documents:
        baseline_key = (document.id, BASELINE_METHOD)
        itersum_key = (document.id, ITERSUM_METHOD)
        if baseline_key not in skip:
            usable = config.payload_usable(counter, question=document.question)
            baseline_text = truncate_first_tokens(document.text, usable, counter)
            row = await _run_arm(document, BASELINE_METHOD, baseline_text, counter, config)
            rows.append(row)
            if on_row is not None:
                on_row(row)
        if itersum_key not in skip:
            row = await _run_arm(document, ITERSUM_METHOD, document.text, counter, config)
            rows.append(row)
            if on_row is not None:
                on_row(row)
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
    участвуют в дельтах; эталоны передаются только метрикам. ``by_arm``
    сохраняет полные метрики обеих веток, ``metrics_hash`` — хеш конфигурации
    BERTScore (E1-D7, E9-D4).
    """
    metric_names = tuple(metrics)
    references = {document.id: document.reference for document in documents}
    summaries: dict[tuple[str, str], str] = {
        (row.id, row.method): row.summary for row in rows if row.error is None
    }
    deltas: dict[str, dict[str, float]] = {}
    by_arm: dict[tuple[str, str], dict[str, float]] = {}
    excluded: list[str] = []
    metrics_hash: str | None = None
    for document in documents:
        our_summary = summaries.get((document.id, ITERSUM_METHOD))
        baseline_summary = summaries.get((document.id, BASELINE_METHOD))
        if our_summary is None or baseline_summary is None:
            excluded.append(document.id)
            continue
        reference = references[document.id]
        for method, summary in (
            (BASELINE_METHOD, baseline_summary),
            (ITERSUM_METHOD, our_summary),
        ):
            arm_metrics = compute_metrics(
                summary, reference, lang, metric_names, cache_dir=cache_dir
            )
            by_arm[(document.id, method)] = {
                name: cast(float, arm_metrics[name]) for name in metric_names
            }
        deltas[document.id] = {
            name: by_arm[(document.id, ITERSUM_METHOD)][name]
            - by_arm[(document.id, BASELINE_METHOD)][name]
            for name in metric_names
        }
    if "bertscore" in metric_names and by_arm:
        metrics_hash = default_bertscore_hash(lang)
    return PairedReport(
        rows=tuple(rows),
        by_id=deltas,
        excluded_ids=tuple(excluded),
        by_arm=by_arm,
        metrics_hash=metrics_hash,
    )


def default_bertscore_hash(lang: str) -> str:
    """Хеш конфигурации BERTScore по умолчанию для отчёта (E2, E1-D7).

    Повторяет разрешение языка из ``compute_metrics``: для ``auto`` берётся
    первая пара, но для отчётности ``auto`` запрещён — вызывающий указывает
    язык явно (E2-D1).
    """
    if lang == "auto":
        raise ValueError("lang must be explicit for reporting (ru/en)")
    resolved = resolve_berts_config(None, lang)
    return berts_config_hash(resolved, lang)
