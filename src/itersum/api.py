"""Public facade: summarize and summarize_async (B1, spec v1.4 §7.3)."""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING

from itersum.config import SummarizerConfig
from itersum.exceptions import EmptyInputError
from itersum.result import SummaryResult

if TYPE_CHECKING:
    from itersum.core.summarizer import IterativeSummarizer

_ENGINES: dict[str, IterativeSummarizer] = {}


def _validate_text(text: object) -> None:
    """Raise EmptyInputError for None, non-str and whitespace-only input (before any engine)."""
    if not isinstance(text, str):
        raise EmptyInputError("text: expected a non-empty string")
    if not text.strip():
        raise EmptyInputError("text: empty or whitespace-only input")


def _engine(config: SummarizerConfig) -> IterativeSummarizer:
    from itersum.core.summarizer import IterativeSummarizer

    # Один движок (и один клиент с одним RateLimiter) на конфигурацию:
    # параллельные вызовы делят лимиты клиента (B3; регрессия E5 — harness
    # собирал 50 документов, и лимиты «4 одновременных / 60 в минуту»
    # применялись к каждому документу отдельно).
    key = json.dumps(config.to_json(), sort_keys=True)
    engine = _ENGINES.get(key)
    if engine is None:
        engine = IterativeSummarizer(config)
        _ENGINES[key] = engine
    return engine


async def summarize_async(
    text: str, config: SummarizerConfig, question: str | None = None
) -> SummaryResult:
    """Summarize `text` with `config`; coroutine entry point (shared engine).

    ``question`` (E10-D1) подставляется в кастомные шаблоны как ``{question}``
    — переопределение задачи саммаризации (например, QA по длинному документу).
    """
    _validate_text(text)
    return await _engine(config).summarize(text, question)


def summarize(
    text: str, config: SummarizerConfig, question: str | None = None
) -> SummaryResult:
    """Summarize `text` with `config`; synchronous facade over the async engine."""
    _validate_text(text)
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(summarize_async(text, config, question))
    raise RuntimeError("summarize() cannot run inside an event loop; use summarize_async()")
