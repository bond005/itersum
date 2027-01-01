"""H10-D6a: reduced-matrix fixture loading and validation."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from tests.evaluation.h10.conftest import FIXTURE_PATH

from itersum.evaluation.h10.errors import InvalidInputError
from itersum.evaluation.h10.fixture import load_expected, load_fixture


def fixture_dict() -> dict[str, Any]:
    data = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def write_fixture(tmp_path: Path, data: dict[str, Any], name: str = "fixture.json") -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(data, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def test_real_fixture_loads() -> None:
    data = load_fixture(FIXTURE_PATH)
    assert data.schema == "H10.1"
    assert data.purpose == "offline_contract_only"
    assert data.language == "en"
    assert [f"{m.key}:{m.layer}:{m.mode}" for m in data.models] == [
        "gte:8:full",
        "gte:8:window",
        "gte:8:prefix",
        "mnli:19:window",
        "mbert:9:window",
    ]
    splits = {row.split for row in data.rows}
    assert splits == {"development", "validation", "test"}
    assert len(data.rows) == 8
    assert not hasattr(data, "expected")  # expected читается только при сверке


def test_expected_not_parsed_during_load(tmp_path: Path) -> None:
    data = fixture_dict()
    data["expected"] = {"H1": "garbage"}  # невалидный тип не мешает загрузке
    path = write_fixture(tmp_path, data)
    loaded = load_fixture(path)
    assert loaded.models


def test_load_expected_returns_raw_dict() -> None:
    assert load_expected(FIXTURE_PATH) == fixture_dict()["expected"]


ROW = ["development", "a", "a3", 0, [0.1, 0.9, 0.2, 0.2, 0.4]]


@pytest.mark.parametrize(
    ("mutate", "fragment"),
    [
        (lambda d: d.update(extra=1), "unknown field"),
        (lambda d: d.update(schema="H10.2"), "schema"),
        (lambda d: d.update(purpose="production"), "purpose"),
        (lambda d: d.update(language="de"), "language"),
        (lambda d: d.update(seed="42"), "seed"),
        (lambda d: d.update(models=["foo:1:window"]), "model"),
        (lambda d: d.update(models=["mbert:9:full"]), "mode"),
        (lambda d: d.update(models=["gte:13:full"]), "layer"),
        (lambda d: d.update(models=["gte:8:full", "gte:8:full"]), "duplicate"),
        (lambda d: d.update(columns=["split", "group_id", "item_id", "target"]), "columns"),
        (lambda d: d.update(rows=[]), "rows"),
        (lambda d: d.update(rows=d["rows"] + [ROW[:4] + [[0.1, 0.2]]]), "scores"),
        (lambda d: d.update(rows=d["rows"] + [["development", "a", "a1", 0, ROW[4]]]), "duplicate"),
        (lambda d: d.update(rows=d["rows"] + [["prod", "a", "a3", 0, ROW[4]]]), "split"),
        (lambda d: d.update(rows=d["rows"] + [["development", "a", "a3", 1.5, ROW[4]]]), "target"),
        (lambda d: d.update(rows=d["rows"] + [ROW[:4] + [[0.1, 0.9, 2.0, 0.2, 0.4]]]), "scores"),
        (lambda d: d.update(rows=d["rows"] + [[ROW[0], ROW[1], ROW[2], "0", ROW[4]]]), "target"),
    ],
)
def test_fixture_rejections(
    tmp_path: Path, mutate: Callable[[dict[str, Any]], None], fragment: str
) -> None:
    data = fixture_dict()
    mutate(data)
    path = write_fixture(tmp_path, data)
    with pytest.raises(InvalidInputError, match=fragment):
        load_fixture(path)


def test_fixture_nan_literal_rejected(tmp_path: Path) -> None:
    path = tmp_path / "fixture.json"
    path.write_text(
        json.dumps(fixture_dict()).replace("0.1, 0.9, 0.2, 0.2, 0.4", "NaN, 0.9, 0.2, 0.2, 0.4"),
        encoding="utf-8",
    )
    with pytest.raises(InvalidInputError, match="NaN|constant|number"):
        load_fixture(path)


def test_fixture_missing_file(tmp_path: Path) -> None:
    with pytest.raises(InvalidInputError):
        load_fixture(tmp_path / "absent.json")


def test_fixture_models_not_a_list(tmp_path: Path) -> None:
    data = fixture_dict()
    data["models"] = "gte:8:full"
    with pytest.raises(InvalidInputError, match="models"):
        load_fixture(write_fixture(tmp_path, data))


def test_fixture_model_entry_not_string(tmp_path: Path) -> None:
    data = fixture_dict()
    data["models"] = [1]
    with pytest.raises(InvalidInputError, match="model"):
        load_fixture(write_fixture(tmp_path, data))


def test_fixture_model_language_mismatch(tmp_path: Path) -> None:
    data = fixture_dict()
    data["language"] = "ru"  # mnli поддерживает только EN
    with pytest.raises(InvalidInputError, match="language"):
        load_fixture(write_fixture(tmp_path, data))


def test_fixture_rows_not_a_list(tmp_path: Path) -> None:
    data = fixture_dict()
    data["rows"] = {}
    with pytest.raises(InvalidInputError, match="rows"):
        load_fixture(write_fixture(tmp_path, data))


def test_fixture_row_not_a_list(tmp_path: Path) -> None:
    data = fixture_dict()
    data["rows"] = [1]
    with pytest.raises(InvalidInputError, match="arity"):
        load_fixture(write_fixture(tmp_path, data))


def test_fixture_invalid_group_and_item_ids(tmp_path: Path) -> None:
    data = fixture_dict()
    data["rows"] = data["rows"] + [["development", 1, "a3", 0, [0.1, 0.9, 0.2, 0.2, 0.4]]]
    with pytest.raises(InvalidInputError, match="group_id"):
        load_fixture(write_fixture(tmp_path, data))
    data = fixture_dict()
    data["rows"] = data["rows"] + [["development", "a", "", 0, [0.1, 0.9, 0.2, 0.2, 0.4]]]
    with pytest.raises(InvalidInputError, match="item_id"):
        load_fixture(write_fixture(tmp_path, data))


def test_fixture_not_an_object(tmp_path: Path) -> None:
    path = tmp_path / "fixture.json"
    path.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(InvalidInputError, match="not a JSON object"):
        load_fixture(path)


def test_fixture_malformed_json(tmp_path: Path) -> None:
    path = tmp_path / "fixture.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(InvalidInputError, match="JSON"):
        load_fixture(path)


def test_load_expected_errors(tmp_path: Path) -> None:
    with pytest.raises(InvalidInputError):
        load_expected(tmp_path / "absent.json")
    data = fixture_dict()
    data.pop("expected")
    with pytest.raises(InvalidInputError, match="expected"):
        load_expected(write_fixture(tmp_path, data))
