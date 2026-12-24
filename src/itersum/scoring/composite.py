"""Composite scoring and winner selection (D4, spec v1.4 §5.2 step 5, §7.4).

Grammar and readability are normalized with min-max inside the candidate
batch of one chunk (zero range normalizes to 0.5), then combined with the
configured weights. RU readability uses the D3 proxy; EN uses the D3 model.
The hf backend is loaded lazily and checked for availability only when
scoring is actually needed; the spacy backend is F-stage.
"""

from __future__ import annotations

import asyncio
import importlib.util
from typing import Protocol

from itersum.config import SummarizerConfig
from itersum.exceptions import InvalidConfigError


class _TextScorer(Protocol):
    async def score(self, text: str) -> float: ...


def _minmax(values: list[float]) -> list[float]:
    """Min-max normalization; zero range normalizes to a neutral 0.5 (D4-D1)."""
    low, high = min(values), max(values)
    if high == low:
        return [0.5] * len(values)
    return [(value - low) / (high - low) for value in values]


class _ProxyReadability:
    """Async adapter over the pure RU proxy function (D3)."""

    async def score(self, text: str) -> float:
        from itersum.scoring.proxy_ru import proxy_readability

        return proxy_readability(text)


class CompositeScorer:
    """Normalizes and combines the per-candidate metric scores of one chunk (D4)."""

    def __init__(
        self,
        config: SummarizerConfig,
        language: str,
        grammar: _TextScorer | None = None,
        readability: _TextScorer | None = None,
    ) -> None:
        self._config = config
        self._language = language
        if grammar is not None and readability is not None:
            self._grammar = grammar
            self._readability = readability
            return
        backend = config.scoring.backend
        if backend == "spacy":
            raise NotImplementedError("the spacy scoring backend lands in F1")
        if importlib.util.find_spec("transformers") is None:
            raise InvalidConfigError(
                "candidate scoring requires the extra 'itersum[scoring]' "
                "(transformers), or the spacy backend (F-stage)"
            )
        from itersum.scoring.grammar import GrammarScorer
        from itersum.scoring.readability import ReadabilityScorer

        self._grammar = GrammarScorer(config, language)
        self._readability = ReadabilityScorer(config) if language == "en" else _ProxyReadability()

    async def score_batch(self, texts: list[str]) -> list[tuple[float, float, float]]:
        """Per-candidate (grammar, readability, composite) for one chunk's batch."""
        grammar = await asyncio.gather(*(self._grammar.score(text) for text in texts))
        readability = await asyncio.gather(*(self._readability.score(text) for text in texts))
        norm_grammar = _minmax(list(grammar))
        norm_readability = _minmax(list(readability))
        weight_grammar, weight_readability = self._config.weights
        return [
            (
                grammar[index],
                readability[index],
                weight_grammar * norm_grammar[index] + weight_readability * norm_readability[index],
            )
            for index in range(len(texts))
        ]
