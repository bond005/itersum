"""Readability scoring for the Hugging Face backend (D3, spec v1.4 §7.4).

EN only: `agentlans/deberta-v3-base-readability-v2` regresses the years of
education; smaller is more readable. The score is normalized to [0, 1] by
inversion and clipping on the 1-20 scale. The RU proxy lives in
`proxy_ru.py` and never touches this module. Lazy loading, thread-pool
inference and SHA-256 caching follow the D2 pattern.
"""

from __future__ import annotations

import asyncio
import hashlib
from typing import Any

from itersum.config import SummarizerConfig

_SCALE_MIN = 1.0
_SCALE_MAX = 20.0


class ReadabilityScorer:
    """Lazy, cached EN readability scorer for the `hf` backend (D3)."""

    def __init__(self, config: SummarizerConfig) -> None:
        self._model_name = config.readability_model_en
        self._pipeline: Any = None
        self._cache: dict[str, float] = {}

    async def score(self, text: str) -> float:
        cache_key = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if cache_key in self._cache:
            return self._cache[cache_key]
        if self._pipeline is None:
            self._pipeline = await asyncio.to_thread(self._load_pipeline)
        outputs = await asyncio.to_thread(self._run_pipeline, text)
        years = float(outputs[0][0]["score"])
        score = max(0.0, min(1.0, (_SCALE_MAX - years) / (_SCALE_MAX - _SCALE_MIN)))
        self._cache[cache_key] = score
        return score

    def _load_pipeline(self) -> Any:
        from transformers import pipeline  # type: ignore[import-not-found]  # lazy optional extra

        return pipeline(
            "text-classification",
            model=self._model_name,
            device=-1,
        )

    def _run_pipeline(self, text: str) -> Any:
        return self._pipeline(
            [text],
            top_k=None,
            max_length=512,
            truncation=True,
        )
