"""H10-D6a: check/select orchestration and result files.

``check --fixture``: проверка примера, подбор на development, проверка на
validation, контрасты на test и сверка с ``expected`` (читается только после
вычислений). ``check --manifest``: структурная проверка манифеста H10.1.
``select --manifest``: матрица подбора ячейки и победители D5b.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from itersum.evaluation.h10.canonical import sha256_hex
from itersum.evaluation.h10.contracts import config_id, manifest_problems, validate_manifest
from itersum.evaluation.h10.errors import InvalidInputError, NoEligibleChoiceError
from itersum.evaluation.h10.fixture import FixtureRow, load_expected, load_fixture
from itersum.evaluation.h10.selection import (
    FIXTURE_DELTA,
    SelectionResult,
    evaluate_test,
    fixed_layer_correlations,
    pearson,
    select_winners,
    select_winners_rows,
)
from itersum.evaluation.h10.tables import SelectionInput, build_selection_input

EXPECTED_TOLERANCE = 1e-10


def _split_rows(rows: Sequence[FixtureRow]) -> dict[str, list[FixtureRow]]:
    splits: dict[str, list[FixtureRow]] = {}
    for row in rows:
        splits.setdefault(row.split, []).append(row)
    return splits


def _matrix(
    rows: Sequence[FixtureRow], model_ids: Sequence[str]
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    targets = {row.item_id: row.target for row in rows}
    scores = {
        cid: {row.item_id: row.scores[index] for row in rows}
        for index, cid in enumerate(model_ids)
    }
    return targets, scores


def fixture_check(path: Path) -> dict[str, Any]:
    """Полный автономный прогон примера D6a; результат включает сверку expected."""
    fixture = load_fixture(path)
    model_ids = [config_id(ref) for ref in fixture.models]
    splits = _split_rows(fixture.rows)

    dev_rows = splits.get("development", [])
    dev_targets, dev_scores = _matrix(dev_rows, model_ids)
    selection = select_winners(list(fixture.models), dev_targets, dev_scores)

    val_rows = splits.get("validation", [])
    val_r: dict[str, float | None] = {}
    if val_rows:
        val_targets, val_scores = _matrix(val_rows, model_ids)
        for label, ref in (("modern", selection.modern), ("legacy", selection.legacy)):
            if ref is None:
                val_r[label] = None
            else:
                cid = config_id(ref)
                val_r[label] = pearson(
                    [val_targets[row.item_id] for row in val_rows],
                    [val_scores[cid][row.item_id] for row in val_rows],
                )
    else:
        val_r = {"modern": None, "legacy": None}

    test_rows = splits.get("test", [])
    test_targets, test_scores = _matrix(test_rows, model_ids)
    outcome = evaluate_test(
        test_targets, test_scores, selection.modern, selection.legacy, delta=FIXTURE_DELTA
    )

    modern_id = config_id(selection.modern) if selection.modern is not None else None
    legacy_id = config_id(selection.legacy) if selection.legacy is not None else None
    selection_section = {
        "development": {
            "modern": modern_id,
            "legacy": legacy_id,
            "overall": config_id(selection.overall) if selection.overall is not None else None,
            "r": selection.r,
            "undefined": list(selection.undefined),
            "n_items": selection.n_items,
            "n_groups": len({row.group_id for row in dev_rows}),
        },
        "validation": {"r": val_r, "n_items": len(val_rows)},
    }
    decisions = {
        **outcome.decisions,
        "H4": "not_applicable",
        "H5": "not_applicable",
        "confirmatory": outcome.confirmatory,
    }
    computed = {
        "schema": "H10.1",
        "mode": "fixture_reduced",
        "fixture": str(path),
        "fixture_sha256": sha256_hex(path.read_bytes()),
        "language": fixture.language,
        "seed": fixture.seed,
        "selection": selection_section,
        "test": {
            "r_modern": outcome.r_modern,
            "r_legacy": outcome.r_legacy,
            "r_window": outcome.r_window,
            "r_prefix": outcome.r_prefix,
            "n_items": len(test_rows),
            "n_groups": len({row.group_id for row in test_rows}),
        },
        "contrasts": outcome.contrasts,
        "undefined": outcome.undefined,
        "undefined_reasons": outcome.reasons,
        "decisions": decisions,
    }
    expected = load_expected(path)
    computed_view = {
        "modern": modern_id,
        "legacy": legacy_id,
        "development_r": [selection.r.get(modern_id), selection.r.get(legacy_id)]
        if modern_id is not None and legacy_id is not None
        else [None, None],
        "test_r": [outcome.r_modern, outcome.r_legacy],
        "H1": outcome.contrasts["H1"],
        "H2": outcome.contrasts["H2"],
        "H3": outcome.contrasts["H3"],
        "undefined": outcome.undefined,
        "confirmatory": outcome.confirmatory,
    }
    diffs: dict[str, str] = {}
    for key, wanted in expected.items():
        if key not in computed_view:
            diffs[key] = "not computed"
            continue
        if not _values_match(computed_view[key], wanted):
            diffs[key] = f"computed {computed_view[key]!r} != expected {wanted!r}"
    return {
        **computed,
        "expected": expected,
        "expected_match": not diffs,
        "expected_diffs": diffs,
    }


def _values_match(computed: Any, expected: Any) -> bool:
    if isinstance(computed, list) and isinstance(expected, list):
        return len(computed) == len(expected) and all(
            _values_match(left, right) for left, right in zip(computed, expected, strict=True)
        )
    if computed is None or expected is None:
        return computed is None and expected is None
    if isinstance(computed, bool) or isinstance(expected, bool):
        return isinstance(computed, bool) and isinstance(expected, bool) and computed == expected
    if isinstance(computed, (int, float)) and isinstance(expected, (int, float)):
        return abs(float(computed) - float(expected)) <= EXPECTED_TOLERANCE
    return bool(computed == expected)


def manifest_check(path: Path) -> dict[str, Any]:
    """Структурная проверка манифеста H10.1 без сетевых вызовов."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise InvalidInputError(f"cannot read manifest {path}: {exc}") from exc
    try:
        data = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise InvalidInputError(f"invalid manifest JSON in {path}: {exc}") from exc
    if not isinstance(data, dict):
        problems = [f"manifest {path} is not a JSON object"]
    else:
        problems = manifest_problems(data)
    return {
        "schema": "H10.1",
        "mode": "manifest",
        "manifest": str(path),
        "manifest_sha256": sha256_hex(raw),
        "status": "ok" if not problems else "invalid",
        "errors": problems,
    }


def _load_manifest(manifest_path: Path) -> Mapping[str, Any]:
    """Прочитать и проверить манифест H10.1; ошибки — InvalidInputError."""
    try:
        raw = manifest_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise InvalidInputError(f"cannot read manifest {manifest_path}: {exc}") from exc
    try:
        data = json.loads(raw)
    except ValueError as exc:
        raise InvalidInputError(f"invalid manifest JSON in {manifest_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise InvalidInputError(f"manifest {manifest_path} is not a JSON object")
    validate_manifest(data)
    return data


def select_manifest(
    manifest_path: Path,
    language: str,
    task: str,
    bin_: str,
    *,
    bootstrap_draws: int = 0,
) -> dict[str, Any]:
    """Подбор победителей по таблицам манифеста (только development).

    Помимо основного подбора по ``quality`` возвращает: корреляции
    фиксированных слоёв D5a (D5b.2), панели по судьям ``mistral``/``glm``
    (D5b.2), подбор с исключением каждого семейства генераторов (D5b.2) и,
    при ``bootstrap_draws > 0``, частоты выбора на кластерных розыгрышах
    development (D5b.6).
    """
    data = _load_manifest(manifest_path)
    selection_input = build_selection_input(
        data, manifest_path.parent, language, task, bin_
    )
    winners = select_winners(
        list(selection_input.configs),
        selection_input.targets,
        selection_input.scores,
        selection_input.costs,
    )
    payload: dict[str, Any] = {
        "schema": "H10.1",
        "track": "A",
        "language": language,
        "task": task,
        "bin": bin_,
        "panel": "development",
        "target": "quality",
        "modern": config_id(winners.modern) if winners.modern is not None else None,
        "legacy": config_id(winners.legacy) if winners.legacy is not None else None,
        "overall": config_id(winners.overall) if winners.overall is not None else None,
        "r": winners.r,
        "undefined": list(winners.undefined),
        "fixed": fixed_layer_correlations(winners),
        "panels": _judge_panels(data, manifest_path.parent, language, task, bin_),
        "leave_one_out": _leave_one_out(
            data, manifest_path.parent, language, task, bin_, selection_input
        ),
        "n_pairs": winners.n_items,
        "n_groups": selection_input.meta["n_groups"],
        "exclusions": selection_input.meta["excluded"],
        "input_sha256": selection_input.meta["input_sha256"],
    }
    if bootstrap_draws > 0:
        payload["selection_frequencies"] = _bootstrap_frequencies(
            selection_input, bootstrap_draws
        )
    return payload


def _winner_section(result: SelectionResult, n_items: int) -> dict[str, Any]:
    return {
        "modern": config_id(result.modern) if result.modern is not None else None,
        "legacy": config_id(result.legacy) if result.legacy is not None else None,
        "overall": config_id(result.overall) if result.overall is not None else None,
        "r": result.r,
        "n_pairs": n_items,
    }


def _judge_panels(
    manifest: Mapping[str, Any],
    base_dir: Path,
    language: str,
    task: str,
    bin_: str,
) -> dict[str, Any]:
    panels: dict[str, Any] = {}
    for field in ("mistral", "glm"):
        try:
            panel = build_selection_input(
                manifest, base_dir, language, task, bin_, target=field
            )
        except InvalidInputError as exc:
            panels[field] = {"status": "missing", "reason": str(exc)}
            continue
        result = select_winners(
            list(panel.configs), panel.targets, panel.scores, panel.costs
        )
        panels[field] = {"status": "ok", **_winner_section(result, result.n_items)}
    return panels


def _leave_one_out(
    manifest: Mapping[str, Any],
    base_dir: Path,
    language: str,
    task: str,
    bin_: str,
    primary: SelectionInput,
) -> dict[str, Any]:
    sections: dict[str, Any] = {}
    for family in primary.meta["origins"]:
        try:
            panel = build_selection_input(
                manifest, base_dir, language, task, bin_, exclude_family=family
            )
        except InvalidInputError as exc:
            sections[str(family)] = {"status": "missing", "reason": str(exc)}
            continue
        try:
            result = select_winners(
                list(panel.configs), panel.targets, panel.scores, panel.costs
            )
        except NoEligibleChoiceError as exc:
            sections[str(family)] = {
                "status": "no_eligible",
                "reason": str(exc),
                "n_pairs": len(panel.targets),
            }
            continue
        sections[str(family)] = {
            "status": "ok",
            **_winner_section(result, result.n_items),
            "excluded_pairs": panel.meta["family_excluded"],
        }
    return sections


def _bootstrap_frequencies(
    selection_input: SelectionInput, n_draws: int
) -> dict[str, object]:
    from collections import Counter

    from itersum.evaluation.h10.resampling import selection_frequencies

    pairs_by_group: dict[str, list[str]] = {}
    for pair_id, group in selection_input.meta["pair_groups"].items():
        pairs_by_group.setdefault(str(group), []).append(str(pair_id))
    observed = sorted(pairs_by_group)
    if len(observed) < 2:
        raise InvalidInputError(
            "selection frequencies need at least two development groups (H10-D5b)"
        )

    def select(drawn: list[str]) -> tuple[str, int] | None:
        counts = Counter(drawn)
        rows: list[tuple[str, float, dict[str, float]]] = []
        for group, multiplicity in counts.items():
            for pair_id in pairs_by_group[group]:
                row = (
                    pair_id,
                    selection_input.targets[pair_id],
                    {
                        config_id(ref): selection_input.scores[config_id(ref)][pair_id]
                        for ref in selection_input.configs
                    },
                )
                for _ in range(multiplicity):
                    rows.append(row)
        try:
            result = select_winners_rows(
                list(selection_input.configs), rows, selection_input.costs
            )
        except NoEligibleChoiceError:
            return None
        overall = result.overall
        if overall is None:
            return None
        return overall.key, overall.layer

    return selection_frequencies(observed, select, n_draws=n_draws)


def write_result(payload: Mapping[str, Any], out: Path | None) -> None:
    """Вывести результат: в файл ``--out`` или в stdout."""
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if out is None:
        print(text, end="")
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")


def run_check_fixture(path: Path, out: Path | None = None) -> int:
    """Код выхода: 0 при совпадении с expected, 4 при расхождении."""
    result = fixture_check(path)
    write_result(result, out)
    return 0 if result["expected_match"] else 4


def run_check_manifest(path: Path, out: Path | None = None) -> int:
    """Код выхода: 0 — манифест корректен, 2 — некорректен."""
    result = manifest_check(path)
    write_result(result, out)
    return 0 if result["status"] == "ok" else 2


def run_select_manifest(
    manifest_path: Path,
    language: str,
    task: str,
    bin_: str,
    out: Path | None = None,
    *,
    bootstrap_draws: int = 0,
) -> int:
    """Код выхода 0; ошибки подбора поднимаются как H10Error."""
    result = select_manifest(
        manifest_path, language, task, bin_, bootstrap_draws=bootstrap_draws
    )
    write_result(result, out)
    return 0


def select_manifest_pilot(
    manifest_path: Path, language: str, task: str, bin_: str
) -> dict[str, Any]:
    """Пилотная симуляция D6a: пять фолдов, исключение по очереди, частоты.

    Подбор повторяется на сплите ``pilot``: компоненты раскладываются на
    фолды ``int(group_id,16) mod 5``, каждый фолд по очереди исключается из
    обучения, победитель применяется к отложенному фолду. Возвращает исходы
    по фолдам, частоты выбора конфигураций и причины ``undefined``.
    """
    from itersum.evaluation.h10.pilot import pilot_fold_simulation

    data = _load_manifest(manifest_path)
    selection_input = build_selection_input(
        data, manifest_path.parent, language, task, bin_, panel="pilot"
    )
    outcomes, frequencies, undefined = pilot_fold_simulation(selection_input)
    return {
        "schema": "H10.1",
        "mode": "pilot_fold_simulation",
        "track": "A",
        "language": language,
        "task": task,
        "bin": bin_,
        "panel": "pilot",
        "folds": [
            {
                "fold": outcome.fold,
                "modern": outcome.modern,
                "legacy": outcome.legacy,
                "overall": outcome.overall,
                "heldout_r": outcome.heldout_r,
                "heldout_n": outcome.heldout_n,
                "training_n_groups": outcome.training_n_groups,
            }
            for outcome in outcomes
        ],
        "frequencies": frequencies,
        "undefined": undefined,
        "n_pairs": len(selection_input.targets),
        "n_groups": selection_input.meta["n_groups"],
        "exclusions": selection_input.meta["excluded"],
        "input_sha256": selection_input.meta["input_sha256"],
    }


def run_select_manifest_pilot(
    manifest_path: Path,
    language: str,
    task: str,
    bin_: str,
    out: Path | None = None,
) -> int:
    """Код выхода 0; ошибки подбора поднимаются как H10Error."""
    result = select_manifest_pilot(manifest_path, language, task, bin_)
    write_result(result, out)
    return 0
