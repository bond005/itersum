"""F1: сборка колёс ``itersum-scorers-{ru,en}`` из артефактов обучения (F1-D9).

``stage_package`` копирует ``model/``, ``calibration.json`` и ``metadata.json``
в каталог пакета колеса, дописывает в копию метаданных ``model_sha256`` (хэш
каталога модели) и поля пакета, при необходимости создаёт ``pyproject.toml``.
``build_wheel`` собирает колесо hatchling'ом и возвращает его путь. Колесо
строится только из записанных артефактов — никакого чтения каталогов после
обучения, кроме валидации наличия файлов.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from importlib import metadata as importlib_metadata
from pathlib import Path

from itersum.exceptions import InvalidConfigError

PACKAGE_NAMES: dict[str, str] = {"ru": "itersum_scorers_ru", "en": "itersum_scorers_en"}
DIST_NAMES: dict[str, str] = {"ru": "itersum-scorers-ru", "en": "itersum-scorers-en"}
DESCRIPTIONS: dict[str, str] = {
    "ru": "Distilled spaCy text-quality scorer for Russian (itersum F1)",
    "en": "Distilled spaCy text-quality scorer for English (itersum F1)",
}

_PYPROJECT_TEMPLATE = """\
[build-system]
requires = ["hatchling>=1.25"]
build-backend = "hatchling.build"

[project]
name = "{dist}"
version = "{version}"
description = "{description}"
requires-python = ">=3.11"
license = "Apache-2.0"
dependencies = ["spacy>=3.7,<4"]

[tool.hatch.build.targets.wheel]
packages = ["{package}"]
"""


def package_name(language: str) -> str:
    if language not in PACKAGE_NAMES:
        raise InvalidConfigError(
            f"pack: unknown language {language!r}; expected one of {sorted(PACKAGE_NAMES)}"
        )
    return PACKAGE_NAMES[language]


def distribution_name(language: str) -> str:
    if language not in DIST_NAMES:
        raise InvalidConfigError(
            f"pack: unknown language {language!r}; expected one of {sorted(DIST_NAMES)}"
        )
    return DIST_NAMES[language]


def default_version() -> str:
    """Версия колеса по умолчанию — установленная версия itersum."""
    try:
        return importlib_metadata.version("itersum")
    except importlib_metadata.PackageNotFoundError:
        return "0.0.0"


def hash_dir(path: Path) -> str:
    """sha256 каталога: файлы, отсортированные по относительному пути."""
    files = sorted(entry for entry in path.rglob("*") if entry.is_file())
    if not files:
        raise InvalidConfigError(f"pack: directory {path} contains no files to hash")
    digest = hashlib.sha256()
    for file in files:
        relative = str(file.relative_to(path)).encode()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(file.read_bytes())
    return digest.hexdigest()


def _validate_artifacts(model_dir: Path) -> None:
    model = model_dir / "model"
    if not model.is_dir():
        raise InvalidConfigError(f"pack: model directory {model} not found")
    if not any(model.rglob("*")):
        raise InvalidConfigError(f"pack: model directory {model} is empty")
    for name in ("calibration.json", "metadata.json"):
        path = model_dir / name
        if not path.is_file():
            raise InvalidConfigError(f"pack: {name} not found in {model_dir}")
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise InvalidConfigError(f"pack: {name} is not valid JSON") from exc


def pyproject_text(language: str, version: str) -> str:
    return _PYPROJECT_TEMPLATE.format(
        dist=distribution_name(language),
        version=version,
        description=DESCRIPTIONS[language],
        package=package_name(language),
    )


def stage_package(
    language: str,
    model_dir: str | Path,
    version: str | None = None,
    scorers_root: str | Path | None = None,
) -> Path:
    """Разложить артефакты обучения в каталог пакета колеса (F1-D9).

    Возвращает каталог пакета (``<root>/<language>/<package>``). Копия
    метаданных внутри пакета дополняется ``model_sha256`` и полями пакета;
    ``pyproject.toml`` пишется, только если отсутствует или версия изменилась.
    """
    package = package_name(language)
    version = version or default_version()
    source = Path(model_dir)
    _validate_artifacts(source)
    root = Path(scorers_root) if scorers_root is not None else Path(__file__).resolve().parents[1]
    language_dir = root / language
    language_dir.mkdir(parents=True, exist_ok=True)
    pyproject = language_dir / "pyproject.toml"
    text = pyproject_text(language, version)
    if not pyproject.is_file() or pyproject.read_text(encoding="utf-8") != text:
        pyproject.write_text(text, encoding="utf-8")
    package_dir = language_dir / package
    data_dir = package_dir / "data"
    model_target = data_dir / "model"
    if model_target.exists():
        shutil.rmtree(model_target)
    shutil.copytree(source / "model", model_target)
    for name in ("calibration.json", "metadata.json"):
        shutil.copyfile(source / name, data_dir / name)
    metadata = json.loads((data_dir / "metadata.json").read_text(encoding="utf-8"))
    metadata["model_sha256"] = hash_dir(source / "model")
    metadata["package"] = {"name": distribution_name(language), "version": version}
    (data_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return package_dir


def build_wheel(
    language: str,
    model_dir: str | Path,
    version: str | None = None,
    out_dir: str | Path | None = None,
    scorers_root: str | Path | None = None,
) -> Path:
    """Собрать колесо ``itersum-scorers-<language>`` и вернуть его путь (F1-D9)."""
    dist = distribution_name(language)
    root = Path(scorers_root) if scorers_root is not None else Path(__file__).resolve().parents[1]
    stage_package(language, model_dir, version=version, scorers_root=root)
    output = (Path(out_dir) if out_dir is not None else root / language / "dist").resolve()
    output.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [sys.executable, "-m", "build", "--wheel", "--outdir", str(output)],
        cwd=root / language,
        check=True,
        capture_output=True,
        text=True,
    )
    wheels = sorted(output.glob(f"{dist.replace('-', '_')}-*.whl"))
    if len(wheels) != 1:
        raise InvalidConfigError(
            f"pack: expected exactly one wheel for {dist} in {output}, found {len(wheels)}"
        )
    return wheels[0]
