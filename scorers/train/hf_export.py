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

# Имена классов единого студента качества (F1-D3): индекс 0 — негатив,
# 1 — позитив; «accept» = лингвистическая приемлемость.
_LABEL_NAMES: dict[str, tuple[str, str]] = {
    "ru": ("unacceptable", "acceptable"),
    "en": ("unacceptable", "acceptable"),
}


def label_names(model: str) -> tuple[str, str]:
    if model not in _LABEL_NAMES:
        raise InvalidConfigError(
            f"label_names: unknown language/model {model!r}; expected one of {sorted(_LABEL_NAMES)}"
        )
    return _LABEL_NAMES[model]


def _split_name(record: Any) -> str:
    return str(record["split"])


def build_hf_dataset(
    records: Sequence[dict[str, Any]],
    model: str,
    seed: int,
) -> Any:
    """Собрать ``datasets.Dataset`` из размеченных записей (F1-D3).

    ``records``: записи с полями ``text``, ``p`` (комбинированная вероятность),
    ``p_grammar``, ``p_readability`` и ``label`` (жёсткая 0/1). Сплиты
    назначаются детерминированным хэшем (80/10/10), соль seed.
    """
    from datasets import ClassLabel, Dataset, Features, Value  # type: ignore[import-not-found]

    negative, positive = label_names(model)
    # p_grammar/p_readability — внутренние компоненты комбинации (F1-D3):
    # остаются в локальных файлах разметки для диагностики F2, в публичный
    # датасет не попадают.
    tagged = [
        {key: value for key, value in record.items() if key in ("text", "p", "label")}
        for record in records
    ]
    tagged = [dict(record, split="") for record in tagged]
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
