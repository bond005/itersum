"""Immutable configuration and validation (B1, spec v1.4 §7.1, A2 D1/D3)."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, fields
from typing import cast

from itersum.exceptions import InvalidConfigError
from itersum.infra.tokens import TokenCounter, compute_usable
from itersum.prompts import FOLD_INSTRUCTIONS, POSITION_WORDS, render_prompt, validate_extra_prompts

_LANGUAGES = ("ru", "en")
_TOKENIZER_BACKENDS = ("auto", "tiktoken", "hf", "local")
_SCORING_BACKENDS = ("auto", "hf", "spacy")
_MIN_USABLE = 512  # A2 D1: normative §7.3, not §5.2


def _check_str(name: str, value: object, non_empty: bool = False) -> None:
    if not isinstance(value, str):
        raise InvalidConfigError(f"{name}: expected str, got {type(value).__name__}")
    if non_empty and not value:
        raise InvalidConfigError(f"{name}: must be non-empty")


def _check_int(name: str, value: object, minimum: int, maximum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidConfigError(f"{name}: expected int, got {type(value).__name__}")
    if not minimum <= value <= maximum:
        raise InvalidConfigError(f"{name}: {value} outside [{minimum}, {maximum}]")


def _check_float(
    name: str,
    value: object,
    minimum: float | None = None,
    maximum: float | None = None,
    minimum_exclusive: bool = False,
) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidConfigError(f"{name}: expected a number, got {type(value).__name__}")
    number = float(value)
    if minimum is not None and (number <= minimum if minimum_exclusive else number < minimum):
        raise InvalidConfigError(f"{name}: {value} is below {minimum}")
    if maximum is not None and number > maximum:
        raise InvalidConfigError(f"{name}: {value} exceeds {maximum}")


def _check_float_tuple(name: str, value: object, minimum: float) -> None:
    if not isinstance(value, tuple) or not value:
        raise InvalidConfigError(f"{name}: expected a non-empty tuple, got {type(value).__name__}")
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)) or item < minimum:
            raise InvalidConfigError(
                f"{name}: invalid entry {item!r}; expected a number >= {minimum}"
            )


@dataclass(frozen=True, repr=False)
class ClientConfig:
    """OpenAI-compatible client settings (spec v1.4 §7.1, `client.*`)."""

    base_url: str = ""
    api_key: str | None = None
    model: str = ""
    rate_min_delay: float = 2.0
    rate_max_simultaneous: int = 10
    rate_max_per_minute: int = 100
    retry_times_sec: tuple[float, ...] = (2, 2, 2, 2, 2)
    cache_dir: str | None = None
    # Таймаут одного запроса (сек): дефолт 300; через ssh-туннели к кластеру
    # ставить 120–180 (урок «Каскада»: полуоткрытые соединения туннеля иначе
    # вешают запрос на весь таймаут).
    timeout_sec: float = 300.0
    # Усилие рассуждений (reasoning_effort) для моделей с принудительным
    # thinking (GLM-5.3-Flash): "low" сводит рассуждения к минимуму и весь
    # бюджет завершения уходит в ответ; None — параметр не передаётся.
    reasoning_effort: str | None = None

    def __post_init__(self) -> None:
        if self.base_url == "":
            object.__setattr__(self, "base_url", os.environ.get("OPENAI_BASE_URL", ""))
        if self.api_key is None:
            object.__setattr__(self, "api_key", os.environ.get("OPENAI_API_KEY"))
        _check_str("client.model", self.model, non_empty=True)
        _check_float("client.rate_min_delay", self.rate_min_delay, minimum=0.0)
        _check_int("client.rate_max_simultaneous", self.rate_max_simultaneous, 1, 1000)
        _check_int("client.rate_max_per_minute", self.rate_max_per_minute, 1, 1_000_000)
        _check_float_tuple("client.retry_times_sec", self.retry_times_sec, minimum=0.0)
        _check_float("client.timeout_sec", self.timeout_sec, minimum=1.0)
        if self.reasoning_effort is not None and self.reasoning_effort not in (
            "low",
            "high",
            "max",
        ):
            raise InvalidConfigError(
                "client.reasoning_effort: expected one of low/high/max or None, "
                f"got {self.reasoning_effort!r}"
            )

    def __repr__(self) -> str:
        safe: dict[str, object] = {}
        for descriptor in fields(self):
            value = getattr(self, descriptor.name)
            safe[descriptor.name] = (
                "<redacted>" if descriptor.name == "api_key" and value else value
            )
        return (
            "ClientConfig(" + ", ".join(f"{name}={value!r}" for name, value in safe.items()) + ")"
        )


@dataclass(frozen=True)
class TokenizerConfig:
    """Tokenizer settings (spec v1.4 §7.1, `tokenizer.*`; ladder per A2 D3)."""

    backend: str = "auto"
    name: str | None = None

    def __post_init__(self) -> None:
        if self.backend not in _TOKENIZER_BACKENDS:
            raise InvalidConfigError(
                f"tokenizer.backend: {self.backend!r}; expected one of {_TOKENIZER_BACKENDS}"
            )
        if self.name is not None:
            _check_str("tokenizer.name", self.name, non_empty=True)


@dataclass(frozen=True)
class ScoringConfig:
    """Candidate scoring settings (spec v1.4 §7.1, `scoring.*`)."""

    backend: str = "auto"
    spacy_package: str = "itersum_scorers"

    def __post_init__(self) -> None:
        if self.backend not in _SCORING_BACKENDS:
            raise InvalidConfigError(
                f"scoring.backend: {self.backend!r}; expected one of {_SCORING_BACKENDS}"
            )
        _check_str("scoring.spacy_package", self.spacy_package, non_empty=True)


@dataclass(frozen=True)
class SummarizerConfig:
    """Immutable summarization configuration (spec v1.4 §7.1, table 6)."""

    max_input_tokens: int
    client: ClientConfig
    max_completion_tokens: int = 512
    overlap_ratio: float = 0.1
    max_depth: int = 8
    n_candidates: int = 3
    n_candidates_final: int = 5
    sampling_temperatures: tuple[float, ...] = (0.3, 0.7, 1.0)
    language: str = "auto"
    grammar_model_en: str = "agentlans/snowflake-arctic-xs-grammar-classifier"
    grammar_model_ru: str = "s-nlp/ruRoberta-large-RuCoLa-v1"
    readability_model_en: str = "agentlans/deberta-v3-base-readability-v2"
    weights: tuple[float, float] = (0.5, 0.5)
    min_compression_ratio: float = 0.95
    prompt_lang: str | None = None
    scoring: ScoringConfig = ScoringConfig()
    tokenizer: TokenizerConfig = TokenizerConfig()
    trace: bool = False
    extra_prompts: dict[str, str] = None  # type: ignore[assignment]
    # Пользовательское дополнение к инструкции (E10-D1, B2-D3): вопрос,
    # критерии, аспекты — любой текст. Рендерится в системный промпт после
    # базовой инструкции, отделённое двумя переводами строки; пустая строка
    # ничего не добавляет. Технические параметры инференса с ним не связаны.
    question: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "extra_prompts", dict(self.extra_prompts or {}))
        self._validate()

    # -- validation (deterministic order; the first violated constraint is reported) --

    def _validate(self) -> None:
        _check_int("max_input_tokens", self.max_input_tokens, 1024, 1_000_000_000)
        _check_int("max_completion_tokens", self.max_completion_tokens, 64, 8192)
        _check_str("question", self.question)
        _check_float("overlap_ratio", self.overlap_ratio, minimum=0.0, maximum=0.25)
        _check_int("max_depth", self.max_depth, 1, 32)
        _check_int("n_candidates", self.n_candidates, 1, 8)
        _check_int("n_candidates_final", self.n_candidates_final, 1, 8)
        _check_float_tuple("sampling_temperatures", self.sampling_temperatures, minimum=0.0)
        if self.language not in _LANGUAGES + ("auto",):
            raise InvalidConfigError(f"language: {self.language!r}; expected ru, en or auto")
        _check_str("grammar_model_en", self.grammar_model_en, non_empty=True)
        _check_str("grammar_model_ru", self.grammar_model_ru, non_empty=True)
        if self.grammar_model_ru.startswith("agentlans/"):
            raise InvalidConfigError(
                "grammar_model_ru: agentlans/* models are blind to Russian morphosyntax "
                "(spec v1.4, appendix A.4); keep s-nlp/ruRoberta-large-RuCoLa-v1"
            )
        _check_str("readability_model_en", self.readability_model_en, non_empty=True)
        if len(self.weights) != 2 or any(
            isinstance(item, bool) or not isinstance(item, (int, float)) for item in self.weights
        ):
            raise InvalidConfigError(f"weights: expected two numbers, got {self.weights!r}")
        if not math.isclose(self.weights[0] + self.weights[1], 1.0, abs_tol=1e-9):
            raise InvalidConfigError(f"weights: {self.weights} must sum to 1.0")
        _check_float(
            "min_compression_ratio",
            self.min_compression_ratio,
            minimum=0.0,
            maximum=1.0,
            minimum_exclusive=True,
        )
        if self.prompt_lang is not None and self.prompt_lang not in _LANGUAGES:
            raise InvalidConfigError(f"prompt_lang: {self.prompt_lang!r}; expected ru or en")
        for kind, template in self.extra_prompts.items():
            _check_str(f"extra_prompts[{kind!r}]", template, non_empty=True)
        validate_extra_prompts(self.extra_prompts)
        self._check_usable()

    def _check_usable(self) -> None:
        """A2 D1: usable must be >= 512, counted with the active tokenizer."""
        usable = self.payload_usable()
        if usable < _MIN_USABLE:
            raise InvalidConfigError(
                f"usable ({usable}) is below {_MIN_USABLE}: "
                "max_input_tokens minus max_completion_tokens minus prompt scaffolding "
                "leaves too little payload budget (A2 D1)"
            )

    def payload_usable(
        self, counter: TokenCounter | None = None, question: str | None = None
    ) -> int:
        """Payload budget in tokens of the active tokenizer (A2 D1).

        With `language = "auto"` the minimum over RU and EN scaffolding is used.
        The engine (B5, C2) reuses this value for chunk sizing decisions.
        ``question`` (E5-D6) overrides ``self.question``; an empty call-time
        question falls back to the configured one, mirroring prompt rendering.
        """
        if counter is None:
            counter = TokenCounter(
                backend=self.tokenizer.backend,
                tokenizer_name=self.tokenizer.name,
                model_name=self.client.model,
            )
        if self.prompt_lang is not None:
            languages: tuple[str, ...] = (self.prompt_lang,)
        elif self.language == "auto":
            languages = _LANGUAGES
        else:
            languages = (self.language,)
        return min(
            self._usable_for_language(counter, language, question=question)
            for language in languages
        )

    def _usable_for_language(
        self, counter: TokenCounter, language: str, question: str | None = None
    ) -> int:
        # Оценка обязана быть ВЕРХНЕЙ ГРАНИЦЕЙ фактического скоффолдинга (I1):
        # системный промпт рендерится так же, как его шлёт движок, — с
        # инструкцией прохода и вопросом; позиционное слово — самое длинное;
        # разряды part/total — с запасом (до 9999 чанков). Иначе чанк ровно в
        # `usable` токенов (жёсткий разрез) давал бы превышение бюджета на
        # пару токенов инструкции. Жёсткая проверка I1 при отправке остаётся
        # последней гарантией для патологических входов.
        question = (question or self.question) or ""
        longest_position = max(POSITION_WORDS[language], key=len)
        scaffolds: list[int] = []
        for instruction in (
            FOLD_INSTRUCTIONS[language]["leaf"],
            FOLD_INSTRUCTIONS[language]["final"],
        ):
            system_tokens = counter.count(
                render_prompt(
                    "system",
                    language,
                    extra_prompts=self.extra_prompts,
                    instruction=instruction,
                    question=question,
                )
            )
            leaf_tokens = counter.count(
                render_prompt(
                    "leaf",
                    language,
                    extra_prompts=self.extra_prompts,
                    part="9999",
                    total="9999",
                    position=longest_position,
                    question=question,
                    text="",
                )
            )
            final_tokens = counter.count(
                render_prompt(
                    "final",
                    language,
                    extra_prompts=self.extra_prompts,
                    part="9999",
                    total="9999",
                    position=longest_position,
                    question=question,
                    text="",
                )
            )
            scaffolds.append(system_tokens + max(leaf_tokens, final_tokens))
        return compute_usable(
            self.max_input_tokens,
            self.max_completion_tokens,
            0,
            max(scaffolds),
        )

    # -- helpers used by the engine --

    def temperatures_for(self, n: int) -> tuple[float, ...]:
        """Sampling temperatures for `n` candidates, cycled over the configured list."""
        return tuple(
            self.sampling_temperatures[i % len(self.sampling_temperatures)] for i in range(n)
        )

    def resolve_prompt_lang(self, text: str) -> str:
        """Prompt language for `text`: explicit prompt_lang, then language, then detection."""
        if self.prompt_lang is not None:
            return self.prompt_lang
        if self.language in _LANGUAGES:
            return self.language
        return detect_language(text)

    # -- JSON round-trip (credentials are never serialized) --

    def to_json(self) -> dict[str, object]:
        """Flat dict with dotted keys; `client.api_key` is excluded."""
        return {
            "max_input_tokens": self.max_input_tokens,
            "max_completion_tokens": self.max_completion_tokens,
            "overlap_ratio": self.overlap_ratio,
            "max_depth": self.max_depth,
            "n_candidates": self.n_candidates,
            "n_candidates_final": self.n_candidates_final,
            "sampling_temperatures": list(self.sampling_temperatures),
            "language": self.language,
            "grammar_model_en": self.grammar_model_en,
            "grammar_model_ru": self.grammar_model_ru,
            "readability_model_en": self.readability_model_en,
            "weights": list(self.weights),
            "min_compression_ratio": self.min_compression_ratio,
            "prompt_lang": self.prompt_lang,
            "trace": self.trace,
            "question": self.question,
            "extra_prompts": dict(self.extra_prompts),
            "scoring.backend": self.scoring.backend,
            "scoring.spacy_package": self.scoring.spacy_package,
            "client.base_url": self.client.base_url,
            "client.model": self.client.model,
            "client.rate_min_delay": self.client.rate_min_delay,
            "client.rate_max_simultaneous": self.client.rate_max_simultaneous,
            "client.rate_max_per_minute": self.client.rate_max_per_minute,
            "client.retry_times_sec": list(self.client.retry_times_sec),
            "client.cache_dir": self.client.cache_dir,
            "client.timeout_sec": self.client.timeout_sec,
            "client.reasoning_effort": self.client.reasoning_effort,
            "tokenizer.backend": self.tokenizer.backend,
            "tokenizer.name": self.tokenizer.name,
        }

    @classmethod
    def from_json(cls, data: dict[str, object]) -> SummarizerConfig:
        """Rebuild from `to_json` output; the API key is re-read from the environment."""
        unknown = sorted(set(data) - set(_JSON_KEYS))
        if unknown:
            raise InvalidConfigError(f"from_json: unknown keys {unknown}")
        if "max_input_tokens" not in data:
            raise InvalidConfigError("from_json: missing required key 'max_input_tokens'")
        if "client.model" not in data:
            raise InvalidConfigError("from_json: missing required key 'client.model'")

        def get(key: str, default: object) -> object:
            return data.get(key, default)

        return cls(
            max_input_tokens=data["max_input_tokens"],  # type: ignore[arg-type]
            max_completion_tokens=get("max_completion_tokens", 512),  # type: ignore[arg-type]
            overlap_ratio=get("overlap_ratio", 0.1),  # type: ignore[arg-type]
            max_depth=get("max_depth", 8),  # type: ignore[arg-type]
            n_candidates=get("n_candidates", 3),  # type: ignore[arg-type]
            n_candidates_final=get("n_candidates_final", 5),  # type: ignore[arg-type]
            sampling_temperatures=tuple(get("sampling_temperatures", (0.3, 0.7, 1.0))),  # type: ignore[arg-type]
            language=get("language", "auto"),  # type: ignore[arg-type]
            grammar_model_en=get(
                "grammar_model_en", "agentlans/snowflake-arctic-xs-grammar-classifier"
            ),  # type: ignore[arg-type]
            grammar_model_ru=get("grammar_model_ru", "s-nlp/ruRoberta-large-RuCoLa-v1"),  # type: ignore[arg-type]
            readability_model_en=get(
                "readability_model_en", "agentlans/deberta-v3-base-readability-v2"
            ),  # type: ignore[arg-type]
            weights=tuple(get("weights", (0.5, 0.5))),  # type: ignore[arg-type]
            min_compression_ratio=get("min_compression_ratio", 0.95),  # type: ignore[arg-type]
            prompt_lang=get("prompt_lang", None),  # type: ignore[arg-type]
            trace=get("trace", False),  # type: ignore[arg-type]
            question=get("question", ""),  # type: ignore[arg-type]
            extra_prompts=dict(cast(dict[str, str], get("extra_prompts", {}))),
            scoring=ScoringConfig(
                backend=get("scoring.backend", "auto"),  # type: ignore[arg-type]
                spacy_package=get("scoring.spacy_package", "itersum_scorers"),  # type: ignore[arg-type]
            ),
            client=ClientConfig(
                base_url=get("client.base_url", ""),  # type: ignore[arg-type]
                api_key=os.environ.get("OPENAI_API_KEY"),
                model=data["client.model"],  # type: ignore[arg-type]
                rate_min_delay=get("client.rate_min_delay", 2.0),  # type: ignore[arg-type]
                rate_max_simultaneous=get("client.rate_max_simultaneous", 10),  # type: ignore[arg-type]
                rate_max_per_minute=get("client.rate_max_per_minute", 100),  # type: ignore[arg-type]
                retry_times_sec=tuple(get("client.retry_times_sec", (2, 2, 2, 2, 2))),  # type: ignore[arg-type]
                cache_dir=get("client.cache_dir", None),  # type: ignore[arg-type]
                timeout_sec=get("client.timeout_sec", 300.0),  # type: ignore[arg-type]
                reasoning_effort=get("client.reasoning_effort", None),  # type: ignore[arg-type]
            ),
            tokenizer=TokenizerConfig(
                backend=get("tokenizer.backend", "auto"),  # type: ignore[arg-type]
                name=get("tokenizer.name", None),  # type: ignore[arg-type]
            ),
        )


_JSON_KEYS = frozenset(
    {
        "max_input_tokens",
        "max_completion_tokens",
        "overlap_ratio",
        "max_depth",
        "n_candidates",
        "n_candidates_final",
        "sampling_temperatures",
        "language",
        "grammar_model_en",
        "grammar_model_ru",
        "readability_model_en",
        "weights",
        "min_compression_ratio",
        "prompt_lang",
        "trace",
        "question",
        "extra_prompts",
        "scoring.backend",
        "scoring.spacy_package",
        "client.base_url",
        "client.model",
        "client.rate_min_delay",
        "client.rate_max_simultaneous",
        "client.rate_max_per_minute",
        "client.retry_times_sec",
        "client.cache_dir",
        "client.timeout_sec",
        "client.reasoning_effort",
        "tokenizer.backend",
        "tokenizer.name",
    }
)


def detect_language(text: str) -> str:
    """'auto' language rule (B1): >= 30% Cyrillic letters -> 'ru', otherwise 'en'."""
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return "en"
    cyrillic = sum("\u0400" <= char <= "\u04ff" for char in letters)
    return "ru" if cyrillic / len(letters) >= 0.30 else "en"
