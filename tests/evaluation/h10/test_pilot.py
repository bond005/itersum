"""H10-D6a: пилотная симуляция подбора по пяти фолдам (pilot.py)."""

from __future__ import annotations

import math

from itersum.evaluation.h10.contracts import config_id, parse_config
from itersum.evaluation.h10.pilot import assign_fold, pilot_fold_simulation
from itersum.evaluation.h10.selection import CostInfo
from itersum.evaluation.h10.tables import SelectionInput


def refs() -> tuple:
    return tuple(parse_config(c) for c in ("gte:1:full", "gte:2:full", "mnli:19:window"))


def selection_input(n_groups: int = 7) -> SelectionInput:
    """Синтетическая матрица: по одной паре на группу, группы-фолды 0..n-1."""
    configs = refs()
    pairs: list[str] = []
    targets: dict[str, float] = {}
    scores: dict[str, dict[str, float]] = {}
    pair_groups: dict[str, str] = {}
    for i in range(n_groups):
        group = f"{i:040x}"
        pair_id = f"p{i}"
        pairs.append(pair_id)
        targets[pair_id] = (i % 3) / 2.0
        pair_groups[pair_id] = group
        for ref in configs:
            cid = config_id(ref)
            scores.setdefault(cid, {})[pair_id] = ((i * 7 + ref.layer) % 11) / 10.0
    return SelectionInput(
        configs=configs,
        targets=targets,
        scores=scores,
        costs={cid: CostInfo() for cid in [config_id(r) for r in configs]},
        meta={"pair_groups": pair_groups, "origins": ["qwen"], "n_groups": n_groups,
              "excluded": 0, "family_excluded": 0, "input_sha256": "0" * 64},
    )


def test_assign_fold_stable() -> None:
    assert assign_fold("0000000000000000000000000000000000000000") == 0
    assert assign_fold(f"{5:040x}") == 0  # 5 % 5
    assert assign_fold(f"{6:040x}") == 1
    assert assign_fold("not-hex") == 0


def test_simulation_frequencies_and_heldout() -> None:
    outcomes, frequencies, undefined = pilot_fold_simulation(selection_input(n_groups=7))
    assert undefined == {}
    assert len(outcomes) == 5
    assert sum(frequencies.values()) == 5
    assert all(o.overall is not None for o in outcomes)
    assert all(o.training_n_groups >= 1 for o in outcomes)
    for outcome in outcomes:
        if outcome.heldout_n >= 2:
            assert outcome.heldout_r is not None and math.isfinite(outcome.heldout_r)
        else:
            assert outcome.heldout_r is None or math.isfinite(outcome.heldout_r)


def test_degenerate_training_undefined() -> None:
    """Одна группа (фолд 0) с двумя парами: исключение фолда 0 вырождено,
    остальные четыре исключения обучаются на фолде 0."""
    configs = refs()
    cid = {config_id(ref): {} for ref in configs}
    for ref in configs:
        cid[config_id(ref)] = {"p1": 0.5, "p2": 0.6}
    degenerate = SelectionInput(
        configs=configs,
        targets={"p1": 0.0, "p2": 1.0},
        scores=cid,
        costs={k: CostInfo() for k in cid},
        meta={"pair_groups": {"p1": "0" * 40, "p2": "0" * 40}, "origins": ["qwen"],
              "n_groups": 1, "excluded": 0, "family_excluded": 0,
              "input_sha256": "0" * 64},
    )
    outcomes, frequencies, undefined = pilot_fold_simulation(degenerate)
    assert len(outcomes) == 5
    assert undefined == {"0": "degenerate training portion: need at least two "
                              "distinct targets (expand the pilot, H10-D6a)"}
    assert sum(frequencies.values()) == 4
