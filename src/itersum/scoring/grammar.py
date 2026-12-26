"""Grammar scoring for the Hugging Face backend (D2, spec v1.4 §7.4, appendix A).

The positive class is selected by exact label equality against the model's
`config.id2label`; there is no substring search anywhere (the classic trap:
`grammatical` is a substring of `ungrammatical`). Models load lazily on the
first `score()` call and run in a thread pool off the asyncio loop; the
`transformers` import lives inside the load path so the base install never
touches it. Scores are cached by the SHA-256 of the text.
"""

from __future__ import annotations

import asyncio
import hashlib
from typing import Any

from itersum.config import SummarizerConfig
from itersum.core.chunker import split_sentences
from itersum.exceptions import InvalidConfigError

# The positive label name per model (D2-D1). The name must be present in the
# model's id2label by exact equality; anything else raises at load time.
_POSITIVE_LABEL: dict[str, str] = {
    "agentlans/snowflake-arctic-xs-grammar-classifier": "grammatical",
    "s-nlp/ruRoberta-large-RuCoLa-v1": "acceptable",
}

_BATCH_SIZE = 32
_MAX_LENGTH = 512


class GrammarScorer:
    """Lazy, cached grammar scorer for the `hf` backend (D2)."""

    def __init__(self, config: SummarizerConfig, language: str) -> None:
        if language not in ("ru", "en"):
            raise InvalidConfigError(f"grammar scoring: unknown text language {language!r}")
        self._language = language
        self._model_name = config.grammar_model_ru if language == "ru" else config.grammar_model_en
        positive = _POSITIVE_LABEL.get(self._model_name)
        if positive is None:
            raise InvalidConfigError(
                f"grammar scoring: unknown positive label for model {self._model_name!r}; "
                "the model is not in the D2 registry"
            )
        self._positive_label = positive
        self._pipeline: Any = None
        self._cache: dict[str, float] = {}

    async def score(self, text: str) -> float:
        """Mean positive-class probability over the candidate's sentences."""
        cache_key = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if cache_key in self._cache:
            return self._cache[cache_key]
        if self._pipeline is None:
            self._pipeline = await asyncio.to_thread(self._load_pipeline)
        sentences = [
            text[span.start : span.end].strip()
            for span in split_sentences(text, self._language)
        ]
        sentences = [sentence for sentence in sentences if sentence]
        if not sentences:
            sentences = [text]
        outputs = await asyncio.to_thread(self._run_pipeline, sentences)
        total = sum(self._positive_score(batch) for batch in outputs)
        mean = total / len(sentences)
        self._cache[cache_key] = mean
        return mean

    def _load_pipeline(self) -> Any:
        from transformers import pipeline  # type: ignore[import-not-found]  # lazy optional extra

        loaded = pipeline(
            "text-classification",
            model=self._model_name,
            device=-1,
        )
        id2label = loaded.model.config.id2label
        labels = set(id2label.values()) if isinstance(id2label, dict) else set()
        if self._positive_label not in labels:
            raise InvalidConfigError(
                f"grammar scoring: positive label {self._positive_label!r} is missing "
                f"from the model's id2label ({sorted(labels)})"
            )
        self._top_k = len(labels)
        return loaded

    def _run_pipeline(self, sentences: list[str]) -> Any:
        return self._pipeline(
            sentences,
            top_k=self._top_k,
            batch_size=_BATCH_SIZE,
            max_length=_MAX_LENGTH,
            truncation=True,
        )

    def _positive_score(self, batch: Any) -> float:
        """The score of the entry whose label equals the positive name exactly."""
        for entry in batch:
            if entry["label"] == self._positive_label:
                return float(entry["score"])
        return 0.0
