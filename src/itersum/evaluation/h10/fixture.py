"""H10-D6a: reduced matrix of H10-example.json.

Пример — автономный контракт: ``target`` изображает ``quality`` на разработке
и человеческий балл на тесте. ``expected`` читается только шагом сверки, после
вычислений (H10-execution D6a). Сокращённый режим в производстве запрещён.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from itersum.evaluation.h10.contracts import LANGUAGES, ConfigRef, config_id, parse_config
from itersum.evaluation.h10.errors import InvalidInputError

COLUMNS = ("split", "group_id", "item_id", "target", "scores")
SPLITS = ("development", "validation", "test")
TOP_FIELDS = frozenset(
    {"schema", "purpose", "seed", "language", "models", "columns", "rows", "expected"}
)


@dataclass(frozen=True)
class FixtureRow:
    """Одна строка сокращённой матрицы."""

    split: str
    group_id: str
    item_id: str
    target: float
    scores: tuple[float, ...]


@dataclass(frozen=True)
class FixtureData:
    """Проверенный автономный пример; поле ``expected`` намеренно отсутствует."""

    schema: str
    purpose: str
    seed: int
    language: str
    models: tuple[ConfigRef, ...]
    rows: tuple[FixtureRow, ...]


def _reject_constant(text: str) -> None:
    raise InvalidInputError(f"non-finite number literal {text!r} in fixture")


def _unit_value(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and 0.0 <= float(value) <= 1.0
    )


def _parse_models(value: Any, language: Any, problems: list[str]) -> tuple[ConfigRef, ...]:
    if not isinstance(value, list) or not value:
        problems.append("invalid models list")
        return ()
    refs: list[ConfigRef] = []
    seen: set[str] = set()
    for entry in value:
        if not isinstance(entry, str):
            problems.append(f"invalid model entry {entry!r}")
            continue
        try:
            ref = parse_config(entry)
        except InvalidInputError as exc:
            problems.append(str(exc))
            continue
        if language in LANGUAGES and language not in ref.languages:
            problems.append(f"model {config_id(ref)} does not support language {language!r}")
        cid = config_id(ref)
        if cid in seen:
            problems.append(f"duplicate model {cid}")
        seen.add(cid)
        refs.append(ref)
    return tuple(refs)


def _parse_rows(value: Any, n_models: int, problems: list[str]) -> tuple[FixtureRow, ...]:
    if not isinstance(value, list) or not value:
        problems.append("invalid rows list")
        return ()
    rows: list[FixtureRow] = []
    seen: set[tuple[str, str]] = set()
    for entry in value:
        if not isinstance(entry, list) or len(entry) != len(COLUMNS):
            problems.append(f"invalid row arity: {entry!r}")
            continue
        split, group_id, item_id, target, scores = entry
        if split not in SPLITS:
            problems.append(f"invalid split {split!r}")
        if not isinstance(group_id, str) or not group_id:
            problems.append(f"invalid group_id {group_id!r}")
        if not isinstance(item_id, str) or not item_id:
            problems.append(f"invalid item_id {item_id!r}")
        target_ok = _unit_value(target)
        if not target_ok:
            problems.append(f"invalid target {target!r}")
        scores_ok = isinstance(scores, list) and len(scores) == n_models
        if not scores_ok:
            problems.append(f"invalid scores {scores!r}")
        else:
            for score in scores:
                if not _unit_value(score):
                    problems.append(f"invalid scores value {score!r} in row for {item_id!r}")
        key = (str(group_id), str(item_id))
        if key in seen:
            problems.append(f"duplicate row (group {group_id!r}, item {item_id!r})")
        seen.add(key)
        rows.append(
            FixtureRow(
                split=str(split),
                group_id=str(group_id),
                item_id=str(item_id),
                target=float(target) if target_ok else 0.0,
                scores=tuple(float(score) for score in scores) if scores_ok else (),
            )
        )
    return tuple(rows)


def load_fixture(path: Path) -> FixtureData:
    """Прочитать и проверить сокращённую матрицу; ``expected`` не читается."""
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise InvalidInputError(f"cannot read fixture {path}: {exc}") from exc
    try:
        data = json.loads(raw, parse_constant=_reject_constant)
    except InvalidInputError:
        raise
    except ValueError as exc:
        raise InvalidInputError(f"invalid fixture JSON in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise InvalidInputError(f"fixture {path} is not a JSON object")
    problems: list[str] = []
    unknown = sorted(set(data) - TOP_FIELDS)
    if unknown:
        problems.append(f"unknown fields: {', '.join(unknown)}")
    if data.get("schema") != "H10.1":
        problems.append(f"unsupported schema {data.get('schema')!r}")
    if data.get("purpose") != "offline_contract_only":
        problems.append(f"unexpected purpose {data.get('purpose')!r}")
    seed = data.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int):
        problems.append(f"invalid seed {seed!r}")
    language = data.get("language")
    if language not in LANGUAGES:
        problems.append(f"invalid language {language!r}")
    models = _parse_models(data.get("models"), language, problems)
    columns = data.get("columns")
    if not isinstance(columns, list) or tuple(columns) != COLUMNS:
        problems.append(f"invalid columns {columns!r}")
    rows = _parse_rows(data.get("rows"), len(models), problems)
    if problems:
        raise InvalidInputError(f"invalid fixture {path}: " + "; ".join(problems))
    assert isinstance(seed, int) and not isinstance(seed, bool)
    return FixtureData(
        schema=str(data["schema"]),
        purpose=str(data["purpose"]),
        seed=seed,
        language=str(language),
        models=models,
        rows=rows,
    )


def load_expected(path: Path) -> dict[str, Any]:
    """Прочитать ``expected`` — только после вычислений, перед сверкой."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise InvalidInputError(f"cannot read expected from {path}: {exc}") from exc
    expected = data.get("expected") if isinstance(data, dict) else None
    if not isinstance(expected, dict):
        raise InvalidInputError(f"fixture {path} has no expected object")
    return expected
