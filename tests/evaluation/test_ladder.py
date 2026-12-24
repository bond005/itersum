"""E6 tests: ladder allocation and revision pinning."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from itersum.evaluation import ladder
from itersum.exceptions import InvalidConfigError


def write_config(tmp_path: Path, revisions: dict[str, str]) -> Path:
    path = tmp_path / "ladder_config.json"
    path.write_text(json.dumps({"revisions": revisions}), encoding="utf-8")
    return path


def all_pinned() -> dict[str, str]:
    return {dataset: f"rev-{index}" for index, dataset in enumerate(ladder.LADDER_DATASETS)}


def test_ladder_allocation_table() -> None:
    allocation = ladder.assert_ladder_allocation()
    assert allocation == {
        "cnn_dailymail": 50,
        "longbench_gov_report": 20,
        "longbench_multi_news": 15,
        "longbench_qmsum": 15,
        "longbook_sum_eng": 50,
    }
    assert ladder.ULTRA_TASK == "longbook_sum_eng"


def test_load_ladder_config_all_pinned(tmp_path: Path) -> None:
    config = ladder.load_ladder_config(write_config(tmp_path, all_pinned()))
    assert config.revisions == all_pinned()


def test_load_ladder_config_missing_revision(tmp_path: Path) -> None:
    revisions = all_pinned()
    revisions.pop("tau/scrolls")
    with pytest.raises(InvalidConfigError, match="tau/scrolls"):
        ladder.load_ladder_config(write_config(tmp_path, revisions))


def test_load_ladder_config_corrupt(tmp_path: Path) -> None:
    path = tmp_path / "ladder_config.json"
    path.write_text("{broken", encoding="utf-8")
    with pytest.raises(ValueError, match="corrupt"):
        ladder.load_ladder_config(path)


def test_load_ladder_config_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ladder.load_ladder_config(tmp_path / "missing.json")
