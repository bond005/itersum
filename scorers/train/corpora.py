"""F1: сборка корпусов предложений с провенансом (F1-D1).

Источники: Википедия (предложения дампа), LLM-саммари (ответы нескольких
моделей на реальных документах) и синтетические искажения (хвосты шкалы).
Каждая запись несёт источник и провенанс; объём — не менее ``min_sentences``
на модель. Разметку и сплиты делают соседние модули (label.py, split.py).
"""

from __future__ import annotations

import random
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, TypeVar

from itersum.exceptions import InvalidConfigError

SOURCE_WIKIPEDIA = "wikipedia"
SOURCE_LLM_SUMMARIES = "llm_summaries"
SOURCE_SYNTHETIC = "synthetic"
SOURCES = (SOURCE_WIKIPEDIA, SOURCE_LLM_SUMMARIES, SOURCE_SYNTHETIC)

Record = TypeVar("Record")

# Правила фильтрации предложений (общие с E4): 15–400 символов, ≥ 3 слов.
_MIN_LEN = 15
_MAX_LEN = 400
_MIN_WORDS = 3

_SENTENCE_RE = re.compile(r"[^.!?…\n]+[.!?…]*")

_CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")
_LATIN_RE = re.compile(r"[A-Za-z]")


@dataclass(frozen=True)
class SentenceRecord:
    """Предложение корпуса с источником и провенансом (F1-D1)."""

    text: str
    source: str
    provenance: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class CorpusSource:
    """Один источник корпуса: тексты-генератор и провенанс (все его записи)."""

    source: str
    texts: Sequence[str]
    provenance: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class CorpusConfig:
    """Параметры сборки корпуса одной модели (F1-D1)."""

    model: str  # grammar_ru | readability_ru | grammar_en | readability_en
    language: str  # ru | en
    sources: dict[str, CorpusSource]
    min_sentences: int = 200_000
    seed: int = 42


def split_into_sentences(text: str) -> list[str]:
    """Грубый сплит по границам предложений (как в конвейере E4)."""
    return [part.strip() for part in _SENTENCE_RE.findall(text) if part.strip()]


def filter_sentences(sentences: Iterable[str], language: str) -> list[str]:
    """Фильтр E4/F1: 15–400 символов, ≥ 3 слов, алфавит языка обязателен."""
    if language not in ("ru", "en"):
        raise InvalidConfigError(f"filter_sentences: language {language!r}; expected ru or en")
    alphabet = _CYRILLIC_RE if language == "ru" else _LATIN_RE
    kept: list[str] = []
    for sentence in sentences:
        text = sentence.strip()
        if len(text) < _MIN_LEN or len(text) > _MAX_LEN:
            continue
        if len(text.split()) < _MIN_WORDS:
            continue
        if not alphabet.search(text):
            continue
        kept.append(text)
    return kept


def records_from_texts(
    texts: Iterable[str], source: str, provenance: dict[str, str]
) -> list[SentenceRecord]:
    """Записи из текстов одного источника (провенанс — общий на источник)."""
    if source not in SOURCES:
        raise InvalidConfigError(f"records_from_texts: unknown source {source!r}")
    return [SentenceRecord(text=text, source=source, provenance=dict(provenance)) for text in texts]


Record = TypeVar("Record")


def sample_for_share_check(
    records: Sequence[Record], size: int, seed: int
) -> list[Record]:
    """Детерминированная выборка для проверки доли позитивных (F1-D1)."""
    if size <= 0:
        raise InvalidConfigError(f"sample_for_share_check: size must be > 0, got {size}")
    if len(records) <= size:
        return list(records)
    rng = random.Random(seed)
    return rng.sample(list(records), size)


def build_corpus(model: str, config: CorpusConfig) -> list[SentenceRecord]:
    """Собрать корпус модели из сконфигурированных источников (F1-D1).

    Каждый источник фильтруется правилами E4/F1; объём корпуса проверяется
    против ``config.min_sentences`` — меньшее число записей даёт
    ``InvalidConfigError`` (модель не обучается на недособранном корпусе).
    """
    if model != config.model:
        raise InvalidConfigError(f"build_corpus: model {model!r} != config.model {config.model!r}")
    records: list[SentenceRecord] = []
    for name in SOURCES:
        corpus_source = config.sources.get(name)
        if corpus_source is None:
            continue
        if corpus_source.source != name:
            raise InvalidConfigError(
                f"build_corpus: source key {name!r} carries CorpusSource.source "
                f"{corpus_source.source!r}"
            )
        kept = filter_sentences(corpus_source.texts, config.language)
        records.extend(
            records_from_texts(kept, name, corpus_source.provenance)
        )
    if len(records) < config.min_sentences:
        raise InvalidConfigError(
            f"build_corpus: {model} got {len(records)} sentences, "
            f"less than min_sentences={config.min_sentences}"
        )
    return records


def positive_share_check(
    model: str, scores: Sequence[float], low: float = 0.20, high: float = 0.80
) -> float:
    """Ожидаемая доля позитивных = среднее вероятностей учителя (F1-D1).

    Проверка выполняется до полной разметки на детерминированной выборке;
    вне окна 20–80% — ``InvalidConfigError`` (учитель фиксируется как
    not-ready и не обучается). Среднее вероятностей — ожидание доли
    бернуллиевских меток без сэмплировального шума.
    """
    from train.label import check_positive_share

    if not scores:
        raise InvalidConfigError(f"positive_share_check: {model} got no teacher scores")
    share = sum(scores) / len(scores)
    check_positive_share(share, low=low, high=high)
    return share


def provenance_summary(records: Sequence[SentenceRecord]) -> dict[str, Any]:
    """Сводка корпуса для метаданных модели (F1): объёмы и провенансы."""
    counts: dict[str, int] = {}
    provenance: dict[str, dict[str, str]] = {}
    for record in records:
        counts[record.source] = counts.get(record.source, 0) + 1
        provenance.setdefault(record.source, record.provenance)
    return {"counts": counts, "provenance": provenance}
