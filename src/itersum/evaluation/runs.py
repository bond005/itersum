"""E1-D7: run manifests, resume safety and artifact sealing.

Манифест фиксирует условия запуска ДО генерации (ревизии, конфигурация без
секретов, хеш входа, ожидаемые ID, ключи группировки источников, каталог
кэша) и ЗАПЕЧАТЫВАЕТ хеши артефактов после завершения. Возобновление
допускается только при совпадении условий; готовые ключи пропускаются.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class RunManifest:
    """Условия и артефакты одного запуска парного сравнения (E1-D7)."""

    run_id: str
    kind: str  # "pilot" | "acceptance"
    task: str
    language: str
    git_revision: str
    created_at: str
    input_sha256: str
    config: dict[str, object]
    metric_names: tuple[str, ...]
    metrics_hash: str | None = None
    expected_ids: tuple[str, ...] = ()
    source_groups: dict[str, str] = field(default_factory=dict)
    cache_dir: str = ""
    artifacts: dict[str, str] = field(default_factory=dict)  # путь -> sha256


def sha256_file(path: Path) -> str:
    """SHA-256 файла; отсутствующий файл даёт пустую строку."""
    if not path.exists():
        return ""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_manifest(manifest: RunManifest, path: Path) -> None:
    """Записать манифест в JSON (детерминированный порядок ключей)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(asdict(manifest), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def load_manifest(path: Path) -> RunManifest:
    """Прочитать манифест; повреждённый файл — ошибка с именем пути."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        data["metric_names"] = tuple(data["metric_names"])
        data["expected_ids"] = tuple(data["expected_ids"])
        return RunManifest(**data)
    except (json.JSONDecodeError, TypeError, KeyError) as exc:
        raise ValueError(f"invalid manifest {path}: {exc}") from exc


def assert_resumable(manifest: RunManifest, input_sha256: str, config: dict[str, object]) -> None:
    """Возобновление допустимо только при совпадении входа и конфигурации."""
    if manifest.input_sha256 != input_sha256:
        raise ValueError(
            f"input changed for run {manifest.run_id!r}: "
            f"{manifest.input_sha256[:12]} != {input_sha256[:12]} (E1-D7)"
        )
    if manifest.config != config:
        raise ValueError(f"config changed for run {manifest.run_id!r} (E1-D7)")


def seal_manifest(manifest: RunManifest, artifacts: dict[str, Path]) -> RunManifest:
    """Запечатать манифест хешами готовых артефактов (E1-D7)."""
    sealed = {name: sha256_file(path) for name, path in artifacts.items()}
    return RunManifest(
        **{
            **asdict(manifest),
            "artifacts": sealed,
        }
    )


def completed_keys(rows_path: Path) -> set[tuple[str, str]]:
    """Готовые ключи (id, method) из файла записей; без файла — пусто.

    Строки с ошибкой не считаются готовыми: возобновление повторяет
    упавшую ветку (E1-D7); последняя попытка ключа остаётся в файле.
    """
    if not rows_path.exists():
        return set()
    keys: set[tuple[str, str]] = set()
    for line in rows_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("error") is not None:
            continue
        keys.add((str(row["id"]), str(row["method"])))
    return keys


def append_jsonl(path: Path, payload: dict[str, object]) -> None:
    """Дописать одну строку JSONL с немедленным сбросом (E1-D7)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        handle.flush()
