"""itersum: hierarchical (recursive) map-reduce summarization of long texts.

The package summarizes arbitrarily long Russian and English texts with small
LLMs that have a limited context window. The implementation is in progress;
the public API is defined in specifications/B1-api.md.

itersum: иерархическая (рекурсивная) саммаризация длинных текстов по схеме
map-reduce для малых LLM с ограниченным контекстным окном. Реализация в
процессе разработки; публичный API определён в specifications/B1-api_ru.md.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from itersum.api import summarize, summarize_async
from itersum.config import SummarizerConfig
from itersum.exceptions import (
    AllCandidatesRejectedError,
    BudgetViolationError,
    EmptyInputError,
    InvalidConfigError,
)
from itersum.result import SummaryResult, UsageStats

try:
    __version__ = version("itersum")
except PackageNotFoundError:  # pragma: no cover - source tree imported without install
    __version__ = "0.0.0"

__all__ = [
    "__version__",
    "summarize",
    "summarize_async",
    "SummarizerConfig",
    "SummaryResult",
    "UsageStats",
    "BudgetViolationError",
    "InvalidConfigError",
    "EmptyInputError",
    "AllCandidatesRejectedError",
]
