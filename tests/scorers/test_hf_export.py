"""F1 tests: the HF Datasets export (schema and deterministic splits)."""

from __future__ import annotations

import pytest

from itersum.exceptions import InvalidConfigError
from train.hf_export import build_hf_dataset, label_names

RECORDS = [
    {"text": "Студент читает интересную книгу", "p": 0.9, "p_grammar": 0.95,
     "p_readability": 0.85, "label": 1},
    {"text": "Студент читают интересную книгу", "p": 0.1, "p_grammar": 0.05,
     "p_readability": 0.8, "label": 0},
    {"text": "Девочка рисует красивую картину", "p": 0.85, "p_grammar": 0.9,
     "p_readability": 0.8, "label": 1},
    {"text": "Словесный салат пример текста", "p": 0.05, "p_grammar": 0.2,
     "p_readability": 0.03, "label": 0},
    {"text": "Врач выписал нужное лекарство", "p": 0.8, "p_grammar": 0.9,
     "p_readability": 0.7, "label": 1},
]


def test_label_names_per_language() -> None:
    assert label_names("ru") == ("unacceptable", "acceptable")
    assert label_names("en") == ("unacceptable", "acceptable")
    with pytest.raises(InvalidConfigError, match="unknown language"):
        label_names("bogus")


def test_dataset_schema_and_splits() -> None:
    dataset = build_hf_dataset(RECORDS, "ru", seed=7)
    assert dataset.features["text"].dtype == "string"
    assert dataset.features["p"].dtype == "float32"
    assert dataset.features["p_grammar"].dtype == "float32"
    assert dataset.features["p_readability"].dtype == "float32"
    assert dataset.features["split"].dtype == "string"
    assert dataset.features["label"].names == ["unacceptable", "acceptable"]
    assert len(dataset) == len(RECORDS)
    splits = {row["split"] for row in dataset}
    assert splits <= {"train", "calibration", "acceptance"}


def test_split_assignment_is_deterministic() -> None:
    first = [row["split"] for row in build_hf_dataset(RECORDS, "ru", seed=7)]
    second = [row["split"] for row in build_hf_dataset(RECORDS, "ru", seed=7)]
    assert first == second
