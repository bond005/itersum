"""F1 tests: deterministic disjoint splits (F1 testable examples 2)."""

import pytest
from train.split import split_records

from itersum.exceptions import InvalidConfigError


def text_of(record: str) -> str:
    return record


def test_split_determinism_and_disjointness() -> None:
    records = [f"предложение номер {i}" for i in range(3000)]
    first = split_records(records, seed=42, text_of=text_of)
    second = split_records(records, seed=42, text_of=text_of)
    assert first == second
    ids = {id(record) for record in records}
    train_ids = {id(record) for record in first.train}
    cal_ids = {id(record) for record in first.calibration}
    acc_ids = {id(record) for record in first.acceptance}
    assert train_ids.isdisjoint(cal_ids)
    assert train_ids.isdisjoint(acc_ids)
    assert cal_ids.isdisjoint(acc_ids)
    assert train_ids | cal_ids | acc_ids == ids


def test_split_fractions_are_stable() -> None:
    records = [f"предложение номер {i}" for i in range(3000)]
    splits = split_records(records, seed=7, text_of=text_of)
    total = len(records)
    assert abs(len(splits.train) / total - 0.80) < 0.05
    assert abs(len(splits.calibration) / total - 0.10) < 0.05
    assert abs(len(splits.acceptance) / total - 0.10) < 0.05


def test_appending_records_keeps_prior_assignments() -> None:
    records = [f"предложение номер {i}" for i in range(500)]
    before = split_records(records, seed=42, text_of=text_of)
    extended = records + ["новая запись", "ещё одна новая запись"]
    after = split_records(extended, seed=42, text_of=text_of)
    assert set(after.train) == set(before.train) | {
        record for record in extended if record not in records and record in after.train
    }
    assert set(before.train) <= set(after.train)


def test_negative_seed_is_rejected() -> None:
    with pytest.raises(InvalidConfigError, match="seed"):
        split_records(["текст"], seed=-1, text_of=text_of)
