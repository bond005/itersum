"""F1 tests: the HF Datasets export (schema and deterministic splits)."""

from __future__ import annotations

import pytest
from train.hf_export import build_hf_dataset, label_names

from itersum.exceptions import InvalidConfigError

RECORDS = [
    {"text": "Студент читает интересную книгу", "p": 0.95, "label": 1},
    {"text": "Студент читают интересную книгу", "p": 0.05, "label": 0},
    {"text": "Девочка рисует красивую картину", "p": 0.90, "label": 1},
    {"text": "Девочка рисуют красивую картину", "p": 0.08, "label": 0},
    {"text": "Врач выписал нужное лекарство", "p": 0.85, "label": 1},
]


def test_label_names_per_model() -> None:
    assert label_names("grammar_ru") == ("ungrammatical", "grammatical")
    assert label_names("readability_en") == ("unreadable", "readable")
    with pytest.raises(InvalidConfigError, match="unknown model"):
        label_names("bogus")


def test_dataset_schema_and_splits() -> None:
    dataset = build_hf_dataset(RECORDS, "grammar_ru", seed=7)
    assert dataset.features["text"].dtype == "string"
    assert dataset.features["p"].dtype == "float32"
    assert dataset.features["split"].dtype == "string"
    label_feature = dataset.features["label"]
    assert label_feature.names == ["ungrammatical", "grammatical"]
    assert len(dataset) == len(RECORDS)
    splits = {row["split"] for row in dataset}
    assert splits <= {"train", "calibration", "acceptance"}


def test_split_assignment_is_deterministic() -> None:
    first = [row["split"] for row in build_hf_dataset(RECORDS, "grammar_ru", seed=7)]
    second = [row["split"] for row in build_hf_dataset(RECORDS, "grammar_ru", seed=7)]
    assert first == second
