"""F1: экспорт размеченного корпуса в формат Hugging Face Datasets (F1-D1).

Формат соответствует рекомендациям HF для пайплайна классификации текстов:
``{"text": string, "label": ClassLabel}``; дополнительно сохраняются мягкая
вероятность учителя ``p`` (диагностика F2, в обучение не входит) и колонка
``split`` (train / calibration / acceptance, детерминированный хэш-сплит
F1-D1). Карточка датасета (README.md с YAML-тегами) генерируется отдельно в
скрипте ``scripts/f1_make_dataset.py``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from itersum.exceptions import InvalidConfigError
from train.split import split_records

# Имена классов повторяют схемы D2/D3 (индекс 0 — негатив, 1 — позитив),
# чтобы библиотека вызывала ученика без изменений (F1-D1).
_LABEL_NAMES: dict[str, tuple[str, str]] = {
    "grammar_ru": ("ungrammatical", "grammatical"),
    "grammar_en": ("ungrammatical", "grammatical"),
    "readability_ru": ("unreadable", "readable"),
    "readability_en": ("unreadable", "readable"),
}


def label_names(model: str) -> tuple[str, str]:
    if model not in _LABEL_NAMES:
        raise InvalidConfigError(
            f"label_names: unknown model {model!r}; expected one of {sorted(_LABEL_NAMES)}"
        )
    return _LABEL_NAMES[model]


def _split_name(record: Any) -> str:
    return str(record["split"])


def build_hf_dataset(
    records: Sequence[dict[str, Any]],
    model: str,
    seed: int,
) -> Any:
    """Собрать ``datasets.Dataset`` из размеченных записей (F1-D1).

    ``records``: записи с полями ``text``, ``p`` (вероятность учителя) и
    ``label`` (жёсткая 0/1). Сплиты назначаются детерминированным хэшем
    (80/10/10), соль seed; колонки: ``text`` (string), ``p`` (float),
    ``split`` (string), ``label`` (ClassLabel).
    """
    from datasets import ClassLabel, Dataset, Features, Value  # type: ignore[import-not-found]

    negative, positive = label_names(model)
    tagged = [dict(record, split="") for record in records]
    splits = split_records(tagged, seed, text_of=lambda record: str(record["text"]))
    for name, group in (
        ("train", splits.train),
        ("calibration", splits.calibration),
        ("acceptance", splits.acceptance),
    ):
        for record in group:
            record["split"] = name
    features = Features(
        {
            "text": Value("string"),
            "p": Value("float32"),
            "split": Value("string"),
            "label": ClassLabel(names=[negative, positive]),
        }
    )
    return Dataset.from_list(tagged, features=features, split="train")
