"""F1 tests: staging and wheel building for itersum-scorers-{ru,en} (F1-D9)."""

import json
import shutil
import zipfile
from pathlib import Path

import pytest
from train.pack import (
    build_wheel,
    distribution_name,
    hash_dir,
    package_name,
    stage_package,
)

from itersum.exceptions import InvalidConfigError

_RU = "ru"
_EN = "en"


def make_model_dir(root: Path, files: dict[str, str] | None = None) -> Path:
    """Каталог артефактов обучения: model/ + calibration.json + metadata.json."""
    model_dir = root / "trained"
    (model_dir / "model").mkdir(parents=True)
    for relative, content in (files or {"weights.bin": "weights"}).items():
        path = model_dir / "model" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    (model_dir / "calibration.json").write_text(
        json.dumps({"kind": "isotonic", "x": [0.0, 1.0], "y": [0.0, 1.0]}),
        encoding="utf-8",
    )
    (model_dir / "metadata.json").write_text(
        json.dumps({"language": "test", "label_names": ["unacceptable", "acceptable"]}),
        encoding="utf-8",
    )
    return model_dir


def test_package_names() -> None:
    assert package_name(_RU) == "itersum_scorers_ru"
    assert package_name(_EN) == "itersum_scorers_en"
    assert distribution_name(_RU) == "itersum-scorers-ru"
    assert distribution_name(_EN) == "itersum-scorers-en"
    with pytest.raises(InvalidConfigError, match="language"):
        package_name("de")
    with pytest.raises(InvalidConfigError, match="language"):
        distribution_name("de")


def test_hash_dir_deterministic_and_order_independent(tmp_path: Path) -> None:
    first = tmp_path / "first"
    first.mkdir()
    (first / "b.txt").write_text("b", encoding="utf-8")
    (first / "a").mkdir()
    (first / "a" / "c.txt").write_text("c", encoding="utf-8")
    second = tmp_path / "second"
    second.mkdir()
    (second / "a").mkdir()
    (second / "a" / "c.txt").write_text("c", encoding="utf-8")
    (second / "b.txt").write_text("b", encoding="utf-8")
    assert hash_dir(first) == hash_dir(second)
    (second / "b.txt").write_text("x", encoding="utf-8")
    assert hash_dir(first) != hash_dir(second)


def test_hash_dir_empty(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(InvalidConfigError, match="no files"):
        hash_dir(empty)


def test_stage_package_missing_artifacts(tmp_path: Path) -> None:
    root = tmp_path / "scorers"
    missing_model = tmp_path / "missing"
    missing_model.mkdir()
    with pytest.raises(InvalidConfigError, match="model directory"):
        stage_package(_RU, missing_model, scorers_root=root)
    no_calibration = make_model_dir(tmp_path / "trained")
    (no_calibration / "calibration.json").unlink()
    with pytest.raises(InvalidConfigError, match="calibration.json"):
        stage_package(_RU, no_calibration, scorers_root=root)
    no_metadata = make_model_dir(tmp_path / "trained2")
    (no_metadata / "metadata.json").unlink()
    with pytest.raises(InvalidConfigError, match="metadata.json"):
        stage_package(_RU, no_metadata, scorers_root=root)
    empty_model = tmp_path / "trained3"
    (empty_model / "model").mkdir(parents=True)
    (empty_model / "calibration.json").write_text("{}", encoding="utf-8")
    (empty_model / "metadata.json").write_text("{}", encoding="utf-8")
    with pytest.raises(InvalidConfigError, match="empty"):
        stage_package(_RU, empty_model, scorers_root=root)


def test_stage_package_layout(tmp_path: Path) -> None:
    root = tmp_path / "scorers"
    model_dir = make_model_dir(tmp_path)
    package_dir = stage_package(_RU, model_dir, version="1.2.3", scorers_root=root)
    assert package_dir == root / _RU / "itersum_scorers_ru"
    pyproject = (root / _RU / "pyproject.toml").read_text(encoding="utf-8")
    assert 'name = "itersum-scorers-ru"' in pyproject
    assert 'version = "1.2.3"' in pyproject
    assert (package_dir / "data" / "model" / "weights.bin").exists()
    assert (package_dir / "data" / "calibration.json").exists()
    metadata = json.loads((package_dir / "data" / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["language"] == "test"  # исходные поля сохранены
    assert metadata["model_sha256"] == hash_dir(model_dir / "model")
    assert metadata["package"] == {"name": "itersum-scorers-ru", "version": "1.2.3"}


def test_stage_package_rewrites_pyproject_on_version_change(tmp_path: Path) -> None:
    root = tmp_path / "scorers"
    model_dir = make_model_dir(tmp_path)
    stage_package(_EN, model_dir, version="1.0.0", scorers_root=root)
    stage_package(_EN, model_dir, version="1.1.0", scorers_root=root)
    text = (root / _EN / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version = "1.1.0"' in text
    assert 'version = "1.0.0"' not in text


def test_build_wheel(tmp_path: Path) -> None:
    """Реальная сборка колеса в изолированном корне: исходники пакета копируются."""
    root = tmp_path / "scorers"
    (root / _EN).mkdir(parents=True)
    shutil.copytree(
        Path(__file__).resolve().parents[2] / "scorers" / _EN / "itersum_scorers_en",
        root / _EN / "itersum_scorers_en",
    )
    model_dir = make_model_dir(tmp_path)
    wheel = build_wheel(
        _EN,
        model_dir,
        version="0.5.0",
        out_dir=tmp_path / "dist",
        scorers_root=root,
    )
    # PEP 427: имя колеса нормализовано — дефисы заменены подчёркиваниями
    assert wheel.name == "itersum_scorers_en-0.5.0-py3-none-any.whl"
    assert wheel.stat().st_size > 0
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
    assert "itersum_scorers_en/__init__.py" in names
    assert "itersum_scorers_en/data/model/weights.bin" in names
    assert "itersum_scorers_en/data/calibration.json" in names
    assert "itersum_scorers_en/data/metadata.json" in names
