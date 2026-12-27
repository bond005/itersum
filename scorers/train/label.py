"""F1: разметка Бернулли и ворота доли позитивных (F1-D1).

Метки — жёсткие 0/1 по сэмплам Бернулли от вероятностей учителя (§7.4.1:
spaCy TextCategorizer принимает только жёсткие метки). Все сэмплы
детерминированы фиксированным seed.
"""
from __future__ import annotations

import random
from typing import Any

from itersum.exceptions import InvalidConfigError
from itersum.scoring.proxy_ru import proxy_readability

_POSITIVE_SHARE_MIN = 0.20
_POSITIVE_SHARE_MAX = 0.80


def bernoulli_labels(probs: list[float], seed: int) -> list[int]:
    """Жёсткие метки `round(Bernoulli(p))` с фиксированным seed."""
    rng = random.Random(seed)
    labels: list[int] = []
    for prob in probs:
        if not 0.0 <= prob <= 1.0:
            raise InvalidConfigError(f"bernoulli_labels: probability {prob} outside [0, 1]")
        labels.append(1 if rng.random() < prob else 0)
    return labels


def positive_share(labels: list[int]) -> float:
    """Доля позитивных меток; для пустого вектора — 0.0."""
    if not labels:
        return 0.0
    return sum(labels) / len(labels)


def check_positive_share(
    share: float,
    low: float = _POSITIVE_SHARE_MIN,
    high: float = _POSITIVE_SHARE_MAX,
) -> None:
    """Ворота 20–80%: вне окна — InvalidConfigError (модель не обучается)."""
    if not low <= share <= high:
        raise InvalidConfigError(
            f"positive share {share:.1%} outside [{low:.0%}, {high:.0%}]; "
            "adjust the corpus mix and recheck before labeling"
        )


def readability_probability(score: float) -> float:
    """EN-учитель DeBERTa: шкала 1–20 инвертирована → P(positive) = (20 − s) / 19.

    Сырой скор регрессора может выходить за [1, 20] на вырожденных текстах
    (словесный салат: предсказание < 1). Как и рантаймовый ReadabilityScorer,
    клампим шкалу, а не отвергаем: ``P = (20 − clamp(s, 1, 20)) / 19``.
    """
    clamped = min(20.0, max(1.0, score))
    return (20.0 - clamped) / 19.0


def harmonic_mean(p_grammar: float, p_readability: float) -> float:
    """Комбинация учителей для единого студента качества (F1-D3).

    Гармоническое среднее `2·P_g·P_r / (P_g + P_r)`: ноль при нуле любого из
    сигналов; строже арифметического — штрафует расхождение учителей.
    """
    for name, value in (("p_grammar", p_grammar), ("p_readability", p_readability)):
        if not 0.0 <= value <= 1.0:
            raise InvalidConfigError(f"harmonic_mean: {name} {value} outside [0, 1]")
    denominator = p_grammar + p_readability
    if denominator == 0.0:
        return 0.0
    return 2.0 * p_grammar * p_readability / denominator


def combine_signal(
    p_grammar: float,
    p_readability: float | None = None,
    signal: str = "grammar",
) -> float:
    """Целевая вероятность студента по компонентным скорам (F1-D20).

    ``signal="grammar"`` — цель дистилляции по F1-D20: читабельность покинула
    цель, p равно грамматическому скору учителя (аргумент readability
    допускается, но игнорируется — для совместимости вызовов).
    ``signal="combined"`` — прежний рецепт F1-D3 (гармоническое среднее),
    сохранён для воспроизведения исторических разметок.
    """
    if signal not in ("grammar", "combined"):
        raise InvalidConfigError(f"combine_signal: unknown signal {signal!r}")
    if not 0.0 <= p_grammar <= 1.0:
        raise InvalidConfigError(f"combine_signal: p_grammar {p_grammar} outside [0, 1]")
    if signal == "grammar":
        return p_grammar
    if p_readability is None:
        raise InvalidConfigError(
            "combine_signal: signal 'combined' requires p_readability"
        )
    return harmonic_mean(p_grammar, p_readability)


def group_mean(
    values: list[float], group_index: list[int], n_groups: int
) -> list[float]:
    """Среднее значений по группам (per-summary среднее скоров предложений).

    Пустая группа — ошибка разметки (саммарий без валидных предложений не
    должен попадать в поток), а не молчаливый пропуск.
    """
    sums = [0.0] * n_groups
    counts = [0] * n_groups
    for value, group in zip(values, group_index, strict=True):
        if not 0 <= group < n_groups:
            raise InvalidConfigError(
                f"group_mean: group index {group} outside [0, {n_groups})"
            )
        sums[group] += value
        counts[group] += 1
    means: list[float] = []
    for group in range(n_groups):
        if counts[group] == 0:
            raise InvalidConfigError(f"group_mean: group {group} is empty")
        means.append(sums[group] / counts[group])
    return means


def build_grammar_only_records(
    records: list[dict[str, object]],
    components: dict[str, float],
    seed: int = 42,
) -> list[dict[str, object]]:
    """Перевод записей на grammar-only сигнал (F1-D20).

    p := p_grammar из ``components`` (join по тексту), метка — бернуллиевский
    сэмпл новой p с фиксированным seed; прочие поля (source, provenance,
    split) переносятся как есть; компонент ``p_grammar`` сохраняется в записи
    (контракт провенанса F1-D20: компоненты разметки persist всегда).
    Запись без грамматического скора — ошибка разметки, не мягкий пропуск.
    """
    missing = [str(record["text"]) for record in records if str(record["text"]) not in components]
    if missing:
        raise InvalidConfigError(
            f"build_grammar_only_records: {len(missing)} records without a grammar "
            f"score, e.g. {missing[0][:80]!r}"
        )
    probabilities = [components[str(record["text"])] for record in records]
    for probability in probabilities:
        if not 0.0 <= probability <= 1.0:
            raise InvalidConfigError(
                f"build_grammar_only_records: grammar score {probability} outside [0, 1]"
            )
    labels = bernoulli_labels(probabilities, seed=seed)
    out: list[dict[str, object]] = []
    for record, probability, label in zip(records, probabilities, labels, strict=True):
        row = dict(record)
        row["p"] = probability
        row["p_grammar"] = probability
        row["label"] = label
        out.append(row)
    return out


# -- скоринг учителей для разметки (F1-D1) --


_GRAMMAR_TEACHERS: dict[str, tuple[str, str]] = {
    # модель → (id модели HF, имя позитивного класса по id2label; D2-реестр)
    "grammar_en": ("agentlans/snowflake-arctic-xs-grammar-classifier", "grammatical"),
    "grammar_ru": ("s-nlp/ruRoberta-large-RuCoLa-v1", "acceptable"),
}
_READABILITY_EN_TEACHER = "agentlans/deberta-v3-base-readability-v2"
_TEACHER_BATCH = 32
_TEACHER_MAX_LENGTH = 512

_LICENSE_MARKERS = ("Apache-2.0", "RuCoLA")


def check_license_marker(path: str) -> None:
    """Ворота лицензии RU-грамматики (F1-D1): файл отчёта обязан нести
    доказательную цепочку (Apache-2.0 + RuCoLA). Без него ``grammar_ru`` не
    строится — аналог ``--allow-mimic`` в ``run_med_eval.py``.
    """
    from pathlib import Path

    marker = Path(path)
    if not marker.is_file():
        raise InvalidConfigError(
            f"license marker {marker} not found: record the RuCoLA license "
            "evidence in the F1 report before building grammar_ru (F1-D1)"
        )
    text = marker.read_text(encoding="utf-8")
    missing = [token for token in _LICENSE_MARKERS if token not in text]
    if missing:
        raise InvalidConfigError(
            f"license marker {marker} lacks {missing}: the RuCoLA evidence "
            "section (Apache-2.0 repository, third-party text caveat) must be "
            "recorded in the F1 report before building grammar_ru (F1-D1)"
        )


def _load_classifier(model_id: str, device: int) -> Any:
    from transformers import pipeline  # type: ignore[import-not-found]  # ленивый extra

    return pipeline("text-classification", model=model_id, device=device)


def score_teacher(
    model: str,
    sentences: list[str],
    batch: int = _TEACHER_BATCH,
    device: int = -1,
    license_marker: str = "reports/F1-distillation.md",
    readability_ru_mapping: Any = None,
) -> list[float]:
    """Вероятности позитивного класса учителя для каждого предложения (F1-D1).

    ``grammar_ru``/``grammar_en`` — позитивный класс из D2-реестра по точному
    совпадению с ``id2label``; ``readability_en`` — инверсия шкалы 1–20
    (``readability_probability``); ``readability_ru`` — прокси-скор,
    пропущенный через ``readability_ru_mapping`` (монотонная калибровка,
    подогнанная по окну доли; по умолчанию тождество с отсечением [0, 1]).
    """
    if model not in ("grammar_ru", "grammar_en", "readability_ru", "readability_en"):
        raise InvalidConfigError(
            f"score_teacher: unknown model {model!r}; expected one of "
            "grammar_ru, grammar_en, readability_ru, readability_en"
        )
    if not sentences:
        return []
    if model == "grammar_ru":
        check_license_marker(license_marker)
    if model.startswith("grammar"):
        model_id, positive = _GRAMMAR_TEACHERS[model]
        loaded = _load_classifier(model_id, device)
        labels = set(loaded.model.config.id2label.values())
        if positive not in labels:
            raise InvalidConfigError(
                f"score_teacher: positive label {positive!r} missing from "
                f"{model_id} id2label ({sorted(labels)})"
            )
        outputs = loaded(
            sentences,
            top_k=len(labels),
            batch_size=batch,
            max_length=_TEACHER_MAX_LENGTH,
            truncation=True,
        )
        return [
            float(next(entry["score"] for entry in group if entry["label"] == positive))
            for group in outputs
        ]
    if model == "readability_en":
        loaded = _load_classifier(_READABILITY_EN_TEACHER, device)
        outputs = loaded(
            sentences,
            top_k=None,
            batch_size=batch,
            max_length=_TEACHER_MAX_LENGTH,
            truncation=True,
        )
        return [readability_probability(float(group[0]["score"])) for group in outputs]
    def default_mapping(score: float) -> float:
        return max(0.0, min(1.0, score))

    mapping = readability_ru_mapping or default_mapping
    probabilities = [mapping(proxy_readability(sentence)) for sentence in sentences]
    for probability in probabilities:
        if not 0.0 <= probability <= 1.0:
            raise InvalidConfigError(
                f"score_teacher: readability_ru_mapping returned {probability}, "
                "outside [0, 1] — the calibration must map to probabilities"
            )
    return probabilities
