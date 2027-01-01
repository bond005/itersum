"""H10-D6a: run tables, joins and the selection matrix.

Таблицы прогона — JSONL (по одной записи в строке) или parquet; неизвестные
и отсутствующие поля отклоняются. Сбор матрицы подбора: ``scores → pairs →
labels → tasks``, только сплит ``development``; дубли ключа, неполная матрица
и тестовые ID отклоняются (H10-execution D6a).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from itersum.evaluation.h10.canonical import canonical_sha256
from itersum.evaluation.h10.contracts import (
    MODEL_BY_ID,
    MODES_LEGACY,
    MODES_MODERN,
    ConfigRef,
    config_id,
)
from itersum.evaluation.h10.errors import IntegrityError, InvalidInputError
from itersum.evaluation.h10.selection import CostInfo

TASK_FIELDS = (
    "task_id",
    "track",
    "task",
    "language",
    "domain",
    "topic_id",
    "group_id",
    "split",
    "instruction",
    "evidence_ids",
    "reference_id",
    "target_bin",
    "provenance",
    "reserved",
)
PAIR_FIELDS = (
    "pair_id",
    "task_id",
    "candidate_id",
    "origin",
    "variant",
    "bin_ref",
    "bin_cand",
    "status",
)
PAIR_OPTIONAL = ("reason",)
LABEL_FIELDS = ("item_id", "n_valid", "status")
LABEL_OPTIONAL = ("mistral", "glm", "quality", "human", "choice", "human_choice", "reason")
TEXT_FIELDS = ("text_id", "source_ids", "language", "role", "text", "sha256", "sections", "lengths")
SCORE_FIELDS = ("pair_id", "model", "revision", "layer", "mode", "f1", "status")
SCORE_OPTIONAL = (
    "limit",
    "n_ref",
    "n_cand",
    "windows_ref",
    "windows_cand",
    "p",
    "r",
    "elapsed_ms",
    "peak_bytes",
    "reason",
)


@dataclass(frozen=True)
class SelectionInput:
    """Собранная матрица одной ячейки (язык, задача, корзина) на development."""

    configs: tuple[ConfigRef, ...]
    targets: dict[str, float]
    scores: dict[str, dict[str, float]]
    costs: dict[str, CostInfo]
    meta: dict[str, Any]


def read_table(
    path: Path, required: Sequence[str], optional: Sequence[str] = ()
) -> list[dict[str, Any]]:
    """Прочитать JSONL/parquet и проверить поля; ошибки — InvalidInputError."""
    if not path.exists():
        raise InvalidInputError(f"missing table {path}")
    if path.suffix in ("", ".jsonl", ".json"):
        rows = _read_jsonl(path)
    elif path.suffix == ".parquet":
        rows = _read_parquet(path)
    else:
        raise InvalidInputError(f"unsupported table format {path.suffix} for {path}")
    allowed = set(required) | set(optional)
    checked: list[dict[str, Any]] = []
    for number, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise InvalidInputError(f"{path}:{number}: row is not a JSON object")
        unknown = sorted(set(row) - allowed)
        if unknown:
            raise InvalidInputError(f"{path}:{number}: unknown fields {unknown}")
        missing = [field for field in required if field not in row]
        if missing:
            raise InvalidInputError(f"{path}:{number}: missing fields {missing}")
        checked.append(row)
    return checked


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise InvalidInputError(f"cannot read table {path}: {exc}") from exc
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise InvalidInputError(f"{path}:{number}: invalid JSON ({exc})") from exc
        rows.append(row)
    return rows


def _read_parquet(path: Path) -> list[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover — зависит от окружения
        raise InvalidInputError("pyarrow is required for .parquet tables") from exc
    try:
        return list(pq.read_table(path).to_pylist())
    except OSError as exc:  # pragma: no cover — зависит от файла
        raise InvalidInputError(f"cannot read parquet table {path}: {exc}") from exc


def build_selection_input(
    manifest: Mapping[str, Any],
    base_dir: Path,
    language: str,
    task: str,
    bin_: str,
    *,
    target: str = "quality",
    exclude_family: str | None = None,
    panel: str = "development",
) -> SelectionInput:
    """Соединить таблицы манифеста в матрицу подбора одной ячейки (D5b.1).

    ``target`` — числовое поле labels для корреляции (``quality`` по
    умолчанию; D5b.2 повторяет подбор по судьям с ``mistral``/``glm``).
    ``exclude_family`` — панель без семейства генераторов (D5b.2).
    ``panel`` — разбиение строк задач (``development`` по умолчанию;
    пилотная симуляция D6a использует ``pilot``). Строки ``test`` в подбор
    не попадают никогда.
    """
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, list):
        raise InvalidInputError("manifest has no artifacts list")
    by_type: dict[str, list[Path]] = {}
    for entry in artifacts:
        if not isinstance(entry, dict):
            raise InvalidInputError(f"invalid artifact entry {entry!r}")
        path = entry.get("path")
        kind = entry.get("type")
        if isinstance(path, str) and isinstance(kind, str):
            by_type.setdefault(kind, []).append(base_dir / path)

    def one(kind: str) -> Path:
        paths = by_type.get(kind)
        if not paths:
            raise InvalidInputError(f"manifest artifact of type {kind!r} is missing")
        if len(paths) > 1:
            raise InvalidInputError(f"multiple artifacts of type {kind!r}")
        return paths[0]

    tasks_rows = read_table(one("tasks"), TASK_FIELDS)
    pairs_rows = read_table(one("pairs"), PAIR_FIELDS, PAIR_OPTIONAL)
    labels_rows = read_table(one("labels"), LABEL_FIELDS, LABEL_OPTIONAL)
    texts_rows = read_table(one("texts"), TEXT_FIELDS)
    scores_rows = read_table(one("scores"), SCORE_FIELDS, SCORE_OPTIONAL)

    filtered = [
        row
        for row in tasks_rows
        if row["language"] == language and row["task"] == task and row["target_bin"] == bin_
    ]
    if not filtered:
        raise InvalidInputError(f"no tasks for language={language!r} task={task!r} bin={bin_!r}")
    test_ids = sorted({str(row["task_id"]) for row in filtered if row["split"] == "test"})
    if test_ids:
        raise IntegrityError(f"test task IDs reached selection: {test_ids} (H10-D6a)")
    dev_ids = {str(row["task_id"]) for row in filtered if row["split"] == panel}
    if not dev_ids:
        raise InvalidInputError(f"no tasks for panel={panel!r} in language={language!r} "
                                f"task={task!r} bin={bin_!r}")
    task_by_id = {str(row["task_id"]): row for row in filtered if row["split"] == panel}

    seen_pairs: set[str] = set()
    ok_pairs: list[dict[str, Any]] = []
    excluded = 0
    family_excluded = 0
    for row in pairs_rows:
        if str(row["task_id"]) not in dev_ids:
            continue
        pair_id = str(row["pair_id"])
        if pair_id in seen_pairs:
            raise IntegrityError(f"duplicate pair_id {pair_id!r} (H10-D6a)")
        seen_pairs.add(pair_id)
        if row["status"] != "ok":
            excluded += 1
            continue
        if exclude_family is not None and row["origin"] == exclude_family:
            family_excluded += 1
            continue
        ok_pairs.append(row)
    pair_ids = sorted({str(row["pair_id"]) for row in ok_pairs})

    labels_by_item: dict[str, dict[str, Any]] = {}
    for row in labels_rows:
        item = str(row["item_id"])
        if item in labels_by_item:
            raise IntegrityError(f"duplicate label item_id {item!r} (H10-D6a)")
        labels_by_item[item] = row
    targets: dict[str, float] = {}
    for pair_id in pair_ids:
        label = labels_by_item.get(pair_id)
        if label is None or label["status"] != "ok":
            raise InvalidInputError(f"missing usable label for pair {pair_id!r}")
        quality = label.get(target)
        if not isinstance(quality, (int, float)) or isinstance(quality, bool):
            raise InvalidInputError(f"missing {target} for pair {pair_id!r}")
        value = float(quality)
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise InvalidInputError(f"invalid {target} {quality!r} for pair {pair_id!r}")
        targets[pair_id] = value

    texts_by_id: dict[str, dict[str, Any]] = {}
    for row in texts_rows:
        text_id = str(row["text_id"])
        if text_id in texts_by_id:
            raise IntegrityError(f"duplicate text_id {text_id!r} (H10-D6a)")
        texts_by_id[text_id] = row
    for row in ok_pairs:
        candidate = texts_by_id.get(str(row["candidate_id"]))
        if (
            candidate is None
            or candidate["role"] != "candidate"
            or candidate["language"] != language
        ):
            raise InvalidInputError(f"candidate text missing for pair {row['pair_id']!r}")
    for row in filtered:
        if row["split"] != panel:
            continue
        reference = texts_by_id.get(str(row["reference_id"]))
        if (
            reference is None
            or reference["role"] != "reference"
            or reference["language"] != language
        ):
            raise InvalidInputError(f"reference text missing for task {row['task_id']!r}")

    pair_id_set = set(pair_ids)
    configs: dict[str, ConfigRef] = {}
    matrix: dict[str, dict[str, float]] = {}
    seen_cells: set[tuple[str, str]] = set()
    for row in scores_rows:
        pair_id = str(row["pair_id"])
        if pair_id not in pair_id_set:
            continue
        if row["status"] != "ok":
            continue
        spec = MODEL_BY_ID.get(row["model"])
        if spec is None:
            raise InvalidInputError(f"unknown score model {row['model']!r}")
        if row["revision"] != spec.revision:
            raise InvalidInputError(
                f"revision mismatch for {row['model']!r}: {row['revision']!r} != {spec.revision!r}"
            )
        layer = row["layer"]
        if not isinstance(layer, int) or isinstance(layer, bool):
            raise InvalidInputError(f"invalid layer {layer!r} for {spec.key}")
        low, high = spec.layers
        if not low <= layer <= high:
            raise InvalidInputError(f"layer {layer} outside {low}..{high} for {spec.key}")
        mode = row["mode"]
        allowed = MODES_MODERN if spec.modern else MODES_LEGACY
        if mode not in allowed:
            raise InvalidInputError(f"mode {mode!r} invalid for {spec.key}")
        f1 = row["f1"]
        if not isinstance(f1, (int, float)) or isinstance(f1, bool) or not math.isfinite(float(f1)):
            raise InvalidInputError(f"invalid f1 {f1!r} in scores")
        cid = f"{spec.key}:{layer}:{mode}"
        configs[cid] = ConfigRef(
            key=spec.key,
            model_id=spec.model_id,
            revision=spec.revision,
            layer=int(layer),
            mode=str(mode),
            languages=spec.languages,
            modern=spec.modern,
        )
        cell = (pair_id, cid)
        if cell in seen_cells:
            raise IntegrityError(f"duplicate score key {cell} (H10-D6a)")
        seen_cells.add(cell)
        matrix.setdefault(cid, {})[pair_id] = float(f1)

    ordered = sorted(
        configs.values(), key=lambda ref: (ref.model_id, ref.revision, ref.layer, ref.mode)
    )
    if not ordered:
        raise InvalidInputError("no eligible score rows for the requested cell")
    for cid in matrix:
        missing = sorted(pair_id_set - set(matrix[cid]))
        if missing:
            raise InvalidInputError(f"incomplete matrix: {cid} is missing {missing[:5]} (H10-D5b)")

    costs = _read_calibration(by_type)
    pair_groups = {
        str(row["pair_id"]): str(task_by_id[str(row["task_id"])]["group_id"])
        for row in ok_pairs
    }
    origins = sorted({str(row["origin"]) for row in ok_pairs})
    group_ids = {str(row["group_id"]) for row in filtered if row["split"] == panel}
    ordered_ids = [config_id(ref) for ref in ordered]
    input_hash = canonical_sha256(
        {
            "language": language,
            "task": task,
            "bin": bin_,
            "target": target,
            "pairs": pair_ids,
            "targets": {pair_id: targets[pair_id] for pair_id in pair_ids},
            "scores": {
                cid: {pair_id: matrix[cid][pair_id] for pair_id in pair_ids} for cid in ordered_ids
            },
            "costs": {
                cid: {
                    "p95_latency_ms": costs.get(cid, CostInfo()).p95_latency_ms,
                    "peak_bytes": costs.get(cid, CostInfo()).peak_bytes,
                }
                for cid in ordered_ids
            },
        }
    )
    return SelectionInput(
        configs=tuple(ordered),
        targets=targets,
        scores={cid: dict(matrix[cid]) for cid in ordered_ids},
        costs=costs,
        meta={
            "n_groups": len(group_ids),
            "excluded": excluded,
            "family_excluded": family_excluded,
            "pair_groups": pair_groups,
            "origins": origins,
            "input_sha256": input_hash,
        },
    )


def _read_calibration(by_type: Mapping[str, list[Path]]) -> dict[str, CostInfo]:
    paths = by_type.get("calibration")
    if not paths:
        return {}
    if len(paths) > 1:
        raise InvalidInputError("multiple artifacts of type 'calibration'")
    path = paths[0]
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise InvalidInputError(f"cannot read calibration {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise InvalidInputError(f"calibration {path} is not a JSON object")
    costs: dict[str, CostInfo] = {}
    for cid, entry in raw.items():
        if not isinstance(entry, dict):
            raise InvalidInputError(f"invalid calibration entry for {cid!r}")
        latency = entry.get("p95_latency_ms")
        peak = entry.get("peak_bytes")
        if latency is not None and (
            not isinstance(latency, (int, float)) or isinstance(latency, bool)
        ):
            raise InvalidInputError(f"invalid p95_latency_ms {latency!r} for {cid!r}")
        if peak is not None and (not isinstance(peak, int) or isinstance(peak, bool)):
            raise InvalidInputError(f"invalid peak_bytes {peak!r} for {cid!r}")
        costs[cid] = CostInfo(
            p95_latency_ms=float(latency) if latency is not None else None,
            peak_bytes=int(peak) if peak is not None else None,
        )
    return costs
