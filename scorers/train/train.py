"""F1: обучение spaCy-студента (textcat CNN), изотоническая калибровка и метаданные (F1-D9).

Вход обучения — публичный датасет ``bond005/accept`` (F1-D8), загружаемый
штатными средствами Hugging Face Datasets с закреплённой ревизией; сплиты —
собственные сплиты датасета: ``train`` для обучения, ``validation`` для
подгонки калибровки, ``test`` — резерв F2. Пайплайн: обученная базовая модель
(``_BASE_MODELS``) + ``textcat`` с CNN-архитектурой ``TextCatReduce.v1``
(``TEXTCAT_MODEL``). Метки: индекс 0 = ``unacceptable``,
1 = ``acceptable`` (порядок ClassLabel датасета). Обучение программное,
детерминированное (фиксированные seed, мини-батчи с ростом 64 → 512); для
побайтовой воспроизводимости реальных весов вызывающая сторона должна засеять
``random`` и ``numpy`` перед вызовом (это делает ``scripts/f1_train.py``).
spaCy и sklearn импортируются лениво — офлайн-набор работает без них.
"""

from __future__ import annotations

import hashlib
import json
import platform
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from itersum.exceptions import InvalidConfigError
from train.hf_export import label_names
from train.label import check_positive_share, positive_share

_SPLIT_NAMES = ("train", "validation", "test")

# Базовые CPU-пайплайны (F1-D9): обученный токенизатор, парсерная/сентерная
# сегментация предложений и предобученные статические векторы (тир "vectors").
# Компромисс md (решено 26.12.2026): проверенные эмбеддинги spaCy без веса lg —
# колесо влезает в лимит PyPI 100 МБ; lg остаётся записанным путём апгрейда
# (канал GitHub Releases / HF). Версии закрепляются при установке в venv
# обучения и записываются в метаданные модели.
_BASE_MODELS: dict[str, str] = {
    "ru": "ru_core_news_md",
    "en": "en_core_web_md",
}

# Модель textcat (F1-D9, F1-D12, F1-D13): статико-векторный канал в духе
# Kim (2014) с уменьшенной свёрточной частью. pretrained_vectors=true и
# subword_features=false (F1-D12): floret уже субсловный, обучаемые таблицы
# не нужны. F1-D13: width 96→64, depth 4→2, maxout_pieces 3→1,
# window_size 1→2 (рецептивное поле 9 токенов ≈ окна 3–5 слов у Кима) —
# обучаемых ~73 тыс. против 424 тыс., риск оверфиттинга снижен. Конфиг
# целиком попадает в метаданные.
TEXTCAT_MODEL: dict[str, object] = {
    "@architectures": "spacy.TextCatReduce.v1",
    "exclusive_classes": True,
    "use_reduce_first": False,
    "use_reduce_last": False,
    "use_reduce_max": False,
    "use_reduce_mean": True,
    "tok2vec": {
        "@architectures": "spacy.HashEmbedCNN.v2",
        "pretrained_vectors": True,
        "width": 64,
        "depth": 2,
        "embed_size": 64,
        "window_size": 2,
        "maxout_pieces": 1,
        "subword_features": False,
    },
}

def build_textcat_config(architecture: str) -> dict[str, object]:
    """F1-D17: конфиг textcat по архитектуре ('reduce' | 'attention').

    'reduce' — прежний TextCatReduce.v1 + HashEmbedCNN.v2 (F1-D13, ~90 тыс.
    обучаемых параметров). 'attention' — TextCatParametricAttention.v1 с тем
    же ток-энкером в консервативной настройке (width 96, embed_size 2000,
    subword_features true, ~850 тыс. параметров): внимание пулит по-токенно
    вместо reduce_mean. HashEmbedCNN.v2 здесь отдаёт пер-токенные векторы.
    """
    if architecture == "reduce":
        return dict(TEXTCAT_MODEL)
    if architecture == "mean-max":
        # F1-D17: конкатенация global mean и global max пулингов одного
        # ток-энкера — совместный учёт глобального уровня текста и наличия
        # локального сбоя в любом месте. Цена: +128 параметров softmax-входа.
        config = dict(TEXTCAT_MODEL)
        config["use_reduce_max"] = True
        return config
    if architecture == "attention":
        return {
            "@architectures": "spacy.TextCatParametricAttention.v1",
            "exclusive_classes": True,
            "nO": None,
            "tok2vec": {
                "@architectures": "spacy.HashEmbedCNN.v2",
                "pretrained_vectors": True,
                "width": 96,
                "depth": 2,
                "embed_size": 2000,
                "window_size": 1,
                "maxout_pieces": 3,
                "subword_features": True,
            },
        }
    raise InvalidConfigError(f"build_textcat_config: unknown architecture {architecture!r}")


# Учителя, чьи вероятности вошли в разметку (F1-D3: комбинация двух учителей
# на язык). Ревизии моделей записываются в метаданные обучаемой модели.
_TEACHERS: dict[str, dict[str, dict[str, str]]] = {
    "ru": {
        "grammar": {
            "model": "s-nlp/ruRoberta-large-RuCoLa-v1",
            "positive": "acceptable",
        },
        "readability": {
            "model": "proxy (D3 mean sentence length, long-word share, lexical diversity)"
        },
    },
    "en": {
        "grammar": {
            "model": "agentlans/snowflake-arctic-xs-grammar-classifier",
            "positive": "grammatical",
        },
        "readability": {"model": "agentlans/deberta-v3-base-readability-v2"},
    },
}

_PIPE_BATCH = 64


@dataclass(frozen=True)
class TrainingConfig:
    """Настройки обучения студента качества (F1-D9)."""

    language: str = "ru"
    dataset_revision: str | None = None  # закреплённая ревизия bond005/accept
    label_seed: int = 42  # seed разметки Бернулли (из карточки датасета)
    train_seed: int = 20261226  # seed перемешивания эпох
    iterations: int = 300  # потолок эпох; ранняя остановка режет раньше
    patience: int = 10  # эпох без улучшения валидационного лосса до остановки
    dropout: float = 0.2
    l2: float = 0.02
    l2_is_weight_decay: bool = True
    architecture: str = "reduce"
    batch_words_start: int = 2000
    batch_words_stop: int = 8000
    batch_tolerance: float = 0.2
    provenance: dict[str, object] = field(default_factory=dict)


def _validate_config(config: TrainingConfig) -> None:
    if config.language not in ("ru", "en"):
        raise InvalidConfigError(
            f"train_student: unknown language {config.language!r}; expected ru or en"
        )
    if config.iterations < 1:
        raise InvalidConfigError(f"train_student: iterations must be >= 1, got {config.iterations}")
    if config.patience < 0:
        raise InvalidConfigError(f"train_student: patience must be >= 0, got {config.patience}")
    if not 1 <= config.batch_words_start <= config.batch_words_stop:
        raise InvalidConfigError(
            "train_student: batch_words_start must satisfy 1 <= start <= stop, "
            f"got {config.batch_words_start} / {config.batch_words_stop}"
        )
    if not 0.0 <= config.batch_tolerance <= 1.0:
        raise InvalidConfigError(
            f"train_student: batch_tolerance must be within [0, 1], got {config.batch_tolerance}"
        )
    if not 0.0 <= config.dropout <= 0.5:
        raise InvalidConfigError(
            f"train_student: dropout must be within [0, 0.5], got {config.dropout}"
        )
    if config.l2 < 0:
        raise InvalidConfigError(f"train_student: l2 must be >= 0, got {config.l2}")
    if config.architecture not in ("reduce", "attention", "mean-max"):
        raise InvalidConfigError(
            "train_student: architecture must be 'reduce', 'attention' or 'mean-max', "
            f"got {config.architecture!r}"
        )
    for name in ("label_seed", "train_seed"):
        if getattr(config, name) < 0:
            raise InvalidConfigError(
                f"train_student: seed {name} must be >= 0, got {getattr(config, name)}"
            )


def records_from_splits(
    train: list[dict[str, object]],
    validation: list[dict[str, object]],
    test: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Слить строки датасета, пометив каждую её сплитом (train/validation/test).

    Порядок сохраняется: train, затем validation, затем test — как сплиты
    DatasetDict ``bond005/accept``. Чистая функция, testable без ``datasets``.
    """
    records: list[dict[str, object]] = []
    for name, group in zip(_SPLIT_NAMES, (train, validation, test), strict=True):
        for row in group:
            records.append(dict(row, split=name))
    return records


def load_dataset_records(
    language: str,
    revision: str | None = None,
    dataset_name: str = "bond005/accept",
) -> list[dict[str, object]]:
    """Штатная загрузка датасета через Hugging Face Datasets (F1-D9).

    Возвращает записи с полем ``split``; ``revision`` закрепляет версию данных.
    ``datasets`` импортируется лениво — офлайн-набор его не требует.
    """
    from datasets import load_dataset  # type: ignore[import-not-found]

    dataset = load_dataset(dataset_name, language, revision=revision)
    return records_from_splits(
        [dict(row) for row in dataset["train"]],
        [dict(row) for row in dataset["validation"]],
        [dict(row) for row in dataset["test"]],
    )


def validate_records(records: list[dict[str, object]]) -> None:
    """Проверить записи разметки до любых вызовов spaCy (F1-D9, пример 7)."""
    if not records:
        raise InvalidConfigError("validate_records: the record list is empty")
    for index, record in enumerate(records):
        text = record.get("text")
        if not isinstance(text, str) or not text.strip():
            raise InvalidConfigError(f"validate_records: record {index} lacks a non-empty text")
        for name in ("p", "label", "split"):
            if name not in record:
                raise InvalidConfigError(f"validate_records: record {index} lacks field {name}")
        probability = record["p"]
        if not isinstance(probability, (int, float)) or not 0.0 <= float(probability) <= 1.0:
            raise InvalidConfigError(f"validate_records: record {index} has p outside [0, 1]")
        label = record["label"]
        if label not in (0, 1):
            raise InvalidConfigError(f"validate_records: record {index} has label outside {{0, 1}}")
        if record["split"] not in _SPLIT_NAMES:
            raise InvalidConfigError(
                f"validate_records: record {index} has split outside {_SPLIT_NAMES}"
            )


def _build_pipeline(language: str, architecture: str = "reduce") -> Any:
    """Базовый CPU-пайплайн + textcat CNN (TextCatReduce, F1-D9).

    База — обученная модель (``_BASE_MODELS``): токенизатор, векторы и
    textcat. Прочие компоненты (tagger/parser/morphologizer/ner/...) в
    обучении не участвуют и выгружаются (F1-D18): минус ~13 МБ весов в RAM
    и в сохраняемом артефакте; контракт применения (F1-D4-R1) требует
    только токенизатор + textcat.
    """
    import spacy  # type: ignore[import-not-found]  # ленивый импорт: обучение в отдельном venv

    negative, positive = label_names(language)
    nlp = spacy.load(_BASE_MODELS[language])
    for name in list(nlp.pipe_names):
        nlp.remove_pipe(name)
    textcat = nlp.add_pipe("textcat", config={"model": build_textcat_config(architecture)})
    if negative not in textcat.labels:
        textcat.add_label(negative)  # индекс 0
    if positive not in textcat.labels:
        textcat.add_label(positive)  # индекс 1
    return nlp


def _early_stop(losses: list[float], patience: int) -> tuple[bool, int]:
    """(остановиться, лучшая эпоха 1-based): без улучшения ``patience`` эпох."""
    best = min(range(len(losses)), key=losses.__getitem__) + 1
    return (len(losses) - best) >= patience, best


def _soft_ce(q: Any, p: Any) -> float:
    """Бинарная CE вероятностей модели против мягких мишеней (F1-D11).

    ``q`` и ``p`` — numpy-массивы одинаковой формы; значения клампятся.
    """
    import numpy as np  # type: ignore[import-not-found]  # только в venv обучения

    eps = 1e-7
    q = np.clip(np.asarray(q, dtype="float64"), eps, 1.0 - eps)
    p = np.asarray(p, dtype="float64")
    return float(-np.mean(p * np.log(q) + (1.0 - p) * np.log(1.0 - q)))


def _soft_ce_grad(q: Any, p: Any) -> Any:
    """Градиент бинарной CE по вероятности: (q − p) / (q·(1 − q))."""
    import numpy as np  # type: ignore[import-not-found]

    eps = 1e-7
    q = np.asarray(q, dtype="float64")
    p = np.asarray(p, dtype="float64")
    return (q - p) / np.clip(q * (1.0 - q), eps, None)


def _apply_dropout(nlp: Any, dropout: float) -> None:
    """F1-D16: расставить dropout по слоям Dropout дерева textcat.

    Кастомный цикл идёт мимо ``nlp.update``, поэтому spaCy-механизм
    (``textcat.update`` → ``set_dropout_rate``) не срабатывает сам.
    """
    from thinc.api import set_dropout_rate  # ленивый импорт: thinc в обучающем venv

    set_dropout_rate(nlp.get_pipe("textcat").model, dropout)


def _apply_optimizer_settings(optimizer: Any, l2: float, l2_is_weight_decay: bool) -> None:
    """F1-D16: явная регуляризация поверх дефолтного Adam spaCy."""
    optimizer.L2 = l2
    optimizer.L2_is_weight_decay = l2_is_weight_decay


def _soft_update(
    nlp: Any, batch: list[tuple[str, float]], optimizer: Any, dropout: float = 0.0
) -> float:
    """Один шаг мягкоцелевого обучения (F1-D11): thinc-паттерн
    ``begin_update`` → градиент мягкой CE → ``backprop`` → ``finish_update``.
    Документы создаются здесь же из текстов (F1-D18, ленивые Docs)."""
    import numpy as np  # type: ignore[import-not-found]

    textcat = nlp.get_pipe("textcat")
    _apply_dropout(nlp, dropout)
    docs = [nlp.make_doc(text) for text, _probability in batch]
    probabilities = [probability for _text, probability in batch]
    scores, backprop = textcat.model.begin_update(docs)
    positive = np.asarray(scores)[:, 1]
    loss = _soft_ce(positive, probabilities)
    d_scores = np.zeros_like(scores)
    d_scores[:, 1] = _soft_ce_grad(positive, probabilities)
    backprop(d_scores)
    textcat.model.finish_update(optimizer)
    return loss


def _chunked(seq: list[Any], size: int) -> list[list[Any]]:
    """Разбить последовательность на чанки фиксированного размера (F1-D18)."""
    return [seq[i : i + size] for i in range(0, len(seq), size)]


def _validation_metric(
    nlp: Any, validation_docs: list[Any], probabilities: list[float]
) -> float:
    """Мягкая CE вероятности textcat против ``p`` учителя (F1-D11).

    Совпадает с обучающим критерием; веса не меняются (``begin_update`` без
    применения градиентов). Валидация идёт чанками (F1-D18): один вызов
    begin_update над всем корпусом давал многогигабайтный пик RSS.
    """
    import numpy as np  # type: ignore[import-not-found]  # только в venv обучения

    textcat = nlp.get_pipe("textcat")
    loss_sum = 0.0
    total = 0
    for chunk, probs in zip(
        _chunked(validation_docs, 2048),
        _chunked(probabilities, 2048),
        strict=True,
    ):
        # Инференс-режим: thinc 10 убрал is_train из begin_update; predict
        # не включает dropout и не требует обратного прохода (F1-D18).
        scores = textcat.model.predict(chunk)
        positive = np.asarray(scores)[:, 1]
        loss_sum += _soft_ce(positive, probs) * len(chunk)
        total += len(chunk)
    return loss_sum / max(1, total)


def _trim_malloc() -> None:
    """F1-D18: вернуть freed-арены glibc операционной системе.

    Python освобождает объекты счётчиком ссылок, но glibc не всегда возвращает
    страницы ОС — RSS остаётся у high-water mark. На не-glibc платформах
    и при недоступном символе — no-op."""
    import contextlib
    import ctypes

    # malloc_trim есть только в glibc; на прочих платформах — no-op
    with contextlib.suppress(OSError):
        ctypes.CDLL("libc.so.6").malloc_trim(0)


def _count_trainable_params(model: Any) -> int:
    """Сумма размеров обучаемых тензоров thinc-модели (рекурсивно)."""
    total = 0
    for name in model.param_names:
        total += int(model.get_param(name).size)
    for child in model.layers:
        total += _count_trainable_params(child)
    return total


def _make_train_pairs(train_records: list[dict[str, object]]) -> list[tuple[str, float]]:
    """Ленивый формат обучения (F1-D18): пары (текст, p) без предпостроенных
    Docs. Хранение 100+ тыс. spaCy-документов съедало 8–15 ГиБ RAM, тогда
    как строки весят ~100 МБ; Docs создаются по батчам внутри эпохи."""
    return [
        (str(record["text"]), float(cast(float, record["p"])))
        for record in train_records
    ]


def _word_batches(
    pairs: list[tuple[str, float]],
    start_words: int,
    stop_words: int,
    tolerance: float,
) -> list[list[tuple[str, float]]]:
    """F1-D18: батчи по бюджету СЛОВ (совет коллеги, адаптирован под наш
    кастомный цикл вместо ``minibatch`` по числу примеров). Накопление до
    целевого числа слов с допуском ``tolerance``; документ длиннее бюджета
    идёт в батче один — активации ограничены самым длинным документом, а не
    неудачной смесью длин. Целевой размер растёт к ``stop_words``."""
    target = float(start_words)
    batches: list[list[tuple[str, float]]] = []
    batch: list[tuple[str, float]] = []
    words = 0
    for pair in pairs:
        width = len(pair[0].split())
        if batch and words + width > target * (1.0 + tolerance):
            batches.append(batch)
            target = min(float(stop_words), target * 1.001)
            batch, words = [], 0
        batch.append(pair)
        words += width
        if words >= target:
            batches.append(batch)
            target = min(float(stop_words), target * 1.001)
            batch, words = [], 0
    if batch:
        batches.append(batch)
    return batches


def examples_for_init(nlp: Any, pairs: list[tuple[str, float]], language: str) -> list[Any]:
    """Небольшая выборка Examples для nlp.initialize (канонический API
    инициализации размерностей; содержимое cats на размерности не влияет)."""
    from spacy.training import Example  # type: ignore[import-not-found]

    negative, positive = label_names(language)
    return [
        Example.from_dict(
            nlp.make_doc(text),
            # E851: textcat принимает cats только 0/1 (нейтральные значения
            # валидатором запрещены); на инициализацию размерностей содержимое
            # не влияет.
            {"cats": {negative: 0.0, positive: 1.0}},
        )
        for text, _p in pairs[:8]
    ]


def _run_training(
    nlp: Any,
    train_records: list[dict[str, object]],
    validation_records: list[dict[str, object]],
    config: TrainingConfig,
) -> dict[str, object]:
    """Детерминированный цикл мягкоцелевого обучения (F1-D9, F1-D11).

    Критерий — бинарная CE вероятности textcat против мягкой ``p`` учителя
    (дистилляция, Hinton); компонент ``TextCategorizer`` не тронут, модель
    водится напрямую thinc-паттерном ``begin_update``/``backprop``/
    ``finish_update`` — базовые компоненты не вызываются вовсе. Оптимизатор —
    из ``nlp.initialize(get_examples=...)`` (канонический v3 API; веса
    инициализированных компонентов не сбрасываются). Перемешивание эпох — от
    ``random.Random(train_seed + epoch)``; мини-батчи — ``spacy.util.minibatch``
    с ростом. Ранняя остановка: после каждой эпохи считается та же мягкая CE
    на валидации; при ``patience`` эпохах без улучшения веса откатываются к
    лучшей эпохе. Реальные веса побайтно воспроизводимы, если вызывающая
    сторона засеяла numpy/random (см. docstring модуля).

    Возвращает ``{epochs_run, best_epoch, trainable_params,
    validation_metric, objective}`` для метаданных.
    """
    # F1-D18: minibatch/compounding больше не используются (словный батчер)

    train_pairs = _make_train_pairs(train_records)
    validation_probabilities = [float(cast(float, record["p"])) for record in validation_records]
    # Валидационные Docs держим построенными (9–12 тыс. строк ≈ 0.5 ГиБ);
    # обучающие Docs создаются по батчам внутри эпохи (F1-D18).
    validation_docs = [nlp.make_doc(str(record["text"])) for record in validation_records]
    print(
        f"[data] train texts: {len(train_pairs)}, validation docs: {len(validation_docs)}",
        flush=True,
    )
    optimizer = nlp.initialize(
        get_examples=lambda: examples_for_init(nlp, train_pairs, config.language)
    )
    _apply_optimizer_settings(optimizer, config.l2, config.l2_is_weight_decay)
    losses: list[float] = []
    best_bytes: bytes | None = None
    best_epoch = 0
    epochs_run = 0
    for epoch in range(1, config.iterations + 1):
        epochs_run = epoch
        order = list(range(len(train_pairs)))
        random.Random(config.train_seed + epoch).shuffle(order)
        shuffled = [train_pairs[i] for i in order]
        # Наблюдаемость (контракт F1-D18): средняя train-CE эпохи — взвешенное
        # по размерам батчей среднее мягкой CE; разрыв train − val виден
        # в логе по эпохам и растёт при запоминании.
        train_loss_sum = 0.0
        train_examples = 0
        for batch in _word_batches(
            shuffled,
            config.batch_words_start,
            config.batch_words_stop,
            config.batch_tolerance,
        ):
            batch_loss = _soft_update(nlp, batch, optimizer, config.dropout)
            train_loss_sum += batch_loss * len(batch)
            train_examples += len(batch)
        train_ce = train_loss_sum / max(1, train_examples)
        _trim_malloc()
        if validation_docs:
            losses.append(_validation_metric(nlp, validation_docs, validation_probabilities))
            stop, best_epoch = _early_stop(losses, config.patience)
            if len(losses) == best_epoch:
                best_bytes = nlp.to_bytes()
            print(
                f"epoch {epoch}/{config.iterations}: train_ce={train_ce:.4f} "
                f"val_soft_ce={losses[-1]:.4f} gap={losses[-1] - train_ce:+.4f} "
                f"(best {best_epoch}: {min(losses):.4f})",
                flush=True,
            )
            if stop:
                break
        else:
            print(f"epoch {epoch}/{config.iterations}: train_ce={train_ce:.4f}", flush=True)
    if best_bytes is not None and best_epoch < epochs_run:
        nlp.from_bytes(best_bytes)
    textcat = nlp.get_pipe("textcat")
    return {
        "epochs_run": epochs_run,
        "best_epoch": best_epoch if best_bytes is not None else epochs_run,
        "trainable_params": _count_trainable_params(textcat.model),
        "validation_metric": "soft_ce_vs_teacher_p",
        "objective": "soft_ce_vs_teacher_p",
    }


def _sklearn_isotonic() -> Any:
    """Ленивая загрузка IsotonicRegression (sklearn нужен только в venv обучения)."""
    from sklearn.isotonic import IsotonicRegression  # type: ignore[import-not-found]

    return IsotonicRegression


def _fit_calibration(
    nlp: Any, calibration_records: list[dict[str, object]], language: str
) -> dict[str, object]:
    """Изотоника: сырой скор студента → вероятность учителя ``p`` (F1-D9).

    Возвращает JSON-представление отображения (``kind``/``x``/``y``); рантайм
    применяет его линейной интерполяцией (np.interp-семантика), sklearn-объект
    в колесо не попадает.
    """
    texts = [str(record["text"]) for record in calibration_records]
    targets = [float(cast(float, record["p"])) for record in calibration_records]
    _, positive = label_names(language)  # для ru и en позитив называется одинаково
    docs = list(nlp.pipe(texts, batch_size=_PIPE_BATCH))
    scores = [float(doc.cats[positive]) for doc in docs]
    if len(set(scores)) < 2:
        raise InvalidConfigError(
            "train_student: calibration split too small — fewer than two "
            "distinct student scores; calibration cannot be fitted"
        )
    iso = _sklearn_isotonic()(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(scores, targets)
    return {
        "kind": "isotonic",
        "x": [float(value) for value in iso.X_thresholds_],
        "y": [float(value) for value in iso.y_thresholds_],
    }


def _spacy_version() -> str:
    try:
        import spacy  # type: ignore[import-not-found]
    except ImportError:
        return "unavailable"  # офлайн-набор: spaCy не установлен
    return str(spacy.__version__)


def _base_model_info(language: str, nlp: Any) -> dict[str, str]:
    """Имя и версия загруженной базовой модели из её метаданных."""
    meta = getattr(nlp, "meta", None) or {}
    return {
        "name": str(meta.get("name", _BASE_MODELS[language])),
        "version": str(meta.get("version", "unknown")),
    }


# Лицензионный блок модели (PLAN F): код пакета — Apache-2.0; веса студента
# обучены на данных с долей Википедии (CC BY-SA) — share-alike применяется к
# публикуемым весам; базовая модель spaCy — MIT.
_LICENSE: dict[str, str] = {
    "code": "Apache-2.0",
    "weights": "CC BY-SA-4.0 (Wikipedia-derived training data; share-alike, PLAN F)",
    "base_model": "MIT (spaCy trained pipelines)",
}


def build_metadata(
    config: TrainingConfig,
    splits: dict[str, tuple[dict[str, object], ...]],
    calibration: dict[str, object],
    label_sha256: str,
    base_model: dict[str, str],
    training_info: dict[str, object],
) -> dict[str, object]:
    """Метаданные модели (F1-D9): версии, seed, хэши, учителя, провенанс.

    Без временных меток — артефакты обучения побайтно воспроизводимы.
    """
    negative, positive = label_names(config.language)

    def share(records: tuple[dict[str, object], ...]) -> float:
        labels = [cast(int, record["label"]) for record in records]
        return positive_share(labels)

    return {
        "language": config.language,
        "label_names": [negative, positive],
        "label_seed": config.label_seed,
        "train_seed": config.train_seed,
        "spacy_version": _spacy_version(),
        "python_version": platform.python_version(),
        "dataset": {
            "config": "bond005/accept",
            "language": config.language,
            "revision": config.dataset_revision,
            "label_seed": config.label_seed,
            "local_label_sha256": label_sha256,
        },
        "teachers": _TEACHERS[config.language],
        "base_model": base_model,
        "license": dict(_LICENSE),
        "positive_share": {
            "train": share(splits["train"]),
            "validation": share(splits["validation"]),
            "test": share(splits["test"]),
        },
        "training": {
            "iterations": config.iterations,
            "patience": config.patience,
            "batch_words_start": config.batch_words_start,
            "batch_words_stop": config.batch_words_stop,
            "batch_tolerance": config.batch_tolerance,
            "dropout": config.dropout,
            "l2": config.l2,
            "l2_is_weight_decay": config.l2_is_weight_decay,
            "textcat_model": build_textcat_config(config.architecture),
            **training_info,
        },
        "calibration": {"kind": calibration["kind"], "rows": len(splits["validation"])},
        "provenance": dict(config.provenance),
    }


def _write_artifacts(
    nlp: Any, calibration: dict[str, object], metadata: dict[str, object], out_dir: Path
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    nlp.to_disk(out_dir / "model")
    (out_dir / "calibration.json").write_text(
        json.dumps(calibration, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )


def limit_records(records: list[dict[str, object]], limit: int) -> list[dict[str, object]]:
    """Ограничить набор, сохранив пропорции сплитов (80/10/10).

    Для smoke-прогонов: плоское усечение сломалось бы — голова конкатенации
    сплитов состоит только из train, и калибровка осталась бы без валидации.
    """
    if limit <= 0 or limit >= len(records):
        return records
    groups: dict[str, list[dict[str, object]]] = {name: [] for name in _SPLIT_NAMES}
    for record in records:
        groups[str(record["split"])].append(record)
    fraction = limit / len(records)
    kept: list[dict[str, object]] = []
    for name in _SPLIT_NAMES:
        group = groups[name]
        count = min(len(group), round(len(group) * fraction))
        kept.extend(group[:count])
    return kept


def _split_records(
    records: list[dict[str, object]],
) -> dict[str, tuple[dict[str, object], ...]]:
    """Сгруппировать записи по сплитам датасета (train/validation/test)."""
    return {name: tuple(r for r in records if r["split"] == name) for name in _SPLIT_NAMES}


def train_student(
    records: list[dict[str, object]],
    config: TrainingConfig,
    out_dir: str | Path,
    *,
    label_file: str | Path,
) -> Path:
    """Обучить студента и записать ``model/``, ``calibration.json``,
    ``metadata.json`` в ``out_dir`` (F1-D9).

    ``records`` — строки ``bond005/accept`` с полем ``split`` (через
    ``load_dataset_records`` или ``records_from_splits``). ``label_file`` —
    локальный сбалансированный файл разметки (источник ``p_grammar``/
    ``p_readability`` для F2; для обучения не используется, нужен только хэш
    провенанса). Порядок проверок: конфиг → записи → файл разметки → гейт доли
    позитивных на train-сплите → пайплайн → обучение → калибровка.
    """
    _validate_config(config)
    validate_records(records)
    label_path = Path(label_file)
    if not label_path.is_file():
        raise InvalidConfigError(f"train_student: label file {label_path} not found")
    label_sha256 = hashlib.sha256(label_path.read_bytes()).hexdigest()
    splits = _split_records(records)
    if not splits["train"]:
        raise InvalidConfigError("train_student: the train split is empty — nothing to train on")
    train_labels = [cast(int, record["label"]) for record in splits["train"]]
    check_positive_share(positive_share(train_labels))
    nlp = _build_pipeline(config.language, config.architecture)
    training_info = (
        _run_training(nlp, list(splits["train"]), list(splits["validation"]), config) or {}
    )
    calibration = _fit_calibration(nlp, list(splits["validation"]), config.language)
    metadata = build_metadata(
        config,
        splits,
        calibration,
        label_sha256,
        _base_model_info(config.language, nlp),
        training_info,
    )
    _write_artifacts(nlp, calibration, metadata, Path(out_dir))
    return Path(out_dir)
