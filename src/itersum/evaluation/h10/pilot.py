"""H10-D6a §Pilot: пилотная симуляция подбора по пяти фолдам.

Фолды назначаются по ``int(group_id, 16) mod 5``; подбор повторяется пять
раз, каждый раз исключая один фолд из обучения, а выбранные конфигурации
применяются к исключённому фолду (прогноз на отложенной части). Возвращает
частоты выбора конфигураций по фолдам и корреляции на отложенных частях.
Вырожденные фолды (без пар или без оценок) помечаются ``undefined`` с
причиной; D6a требует расширить пилот, если обучающая часть вырождена.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from itersum.evaluation.h10.contracts import config_id
from itersum.evaluation.h10.errors import NoEligibleChoiceError
from itersum.evaluation.h10.selection import select_winners_rows
from itersum.evaluation.h10.tables import SelectionInput

N_FOLDS = 5


def assign_fold(group_id: str) -> int:
    """Фолд компонента: ``int(group_id, 16) mod 5`` (H10-D6a)."""
    try:
        value = int(str(group_id), 16)
    except ValueError:
        return 0
    return value % N_FOLDS


@dataclass(frozen=True)
class FoldOutcome:
    """Итог одного исключения фолда: победители и отложенная корреляция."""

    fold: int
    modern: str | None
    legacy: str | None
    overall: str | None
    heldout_r: float | None
    heldout_n: int
    training_n_groups: int


def pilot_fold_simulation(
    selection_input: SelectionInput,
) -> tuple[list[FoldOutcome], dict[str, int], dict[str, str]]:
    """Пять исключений фолдов: победители, частоты и отложенные прогнозы.

    Возвращает ``(outcomes, frequencies, undefined)``, где ``frequencies`` —
    счётчики выбора конфигурации ``overall`` по фолдам, ``undefined`` —
    причины невычислимых фолдов (ключ — номер фолда строкой).
    """
    fold_of_pair: dict[str, int] = {}
    pairs_by_fold: dict[int, list[tuple[str, float, dict[str, float]]]] = {
        fold: [] for fold in range(N_FOLDS)
    }
    for pair_id, group in selection_input.meta["pair_groups"].items():
        fold = assign_fold(str(group))
        fold_of_pair[str(pair_id)] = fold
        if str(pair_id) in selection_input.targets:
            pairs_by_fold[fold].append(
                (
                    str(pair_id),
                    float(selection_input.targets[str(pair_id)]),
                    {
                        config_id(ref): selection_input.scores[config_id(ref)][str(pair_id)]
                        for ref in selection_input.configs
                    },
                )
            )
    outcomes: list[FoldOutcome] = []
    frequencies: Counter[str] = Counter()
    undefined: dict[str, str] = {}
    for excluded in range(N_FOLDS):
        training = [
            row for fold in range(N_FOLDS) if fold != excluded for row in pairs_by_fold[fold]
        ]
        heldout = pairs_by_fold[excluded]
        if len(training) < 2 or len({t[1] for t in training}) < 2:
            undefined[str(excluded)] = (
                "degenerate training portion: need at least two distinct targets "
                "(expand the pilot, H10-D6a)"
            )
            outcomes.append(
                FoldOutcome(excluded, None, None, None, None, len(heldout), 0)
            )
            continue
        try:
            result = select_winners_rows(
                list(selection_input.configs), training, selection_input.costs
            )
        except NoEligibleChoiceError as exc:
            undefined[str(excluded)] = str(exc)
            outcomes.append(
                FoldOutcome(excluded, None, None, None, None, len(heldout), 0)
            )
            continue
        overall = result.overall
        if overall is None:
            undefined[str(excluded)] = "no eligible overall winner"
            outcomes.append(
                FoldOutcome(excluded, None, None, None, None, len(heldout), 0)
            )
            continue
        frequencies[config_id(overall)] += 1
        heldout_r: float | None = None
        if heldout:
            from itersum.evaluation.h10.selection import pearson

            cid = config_id(overall)
            targets = [row[1] for row in heldout]
            scores = [row[2][cid] for row in heldout]
            heldout_r = pearson(targets, scores)
        outcomes.append(
            FoldOutcome(
                fold=excluded,
                modern=config_id(result.modern) if result.modern is not None else None,
                legacy=config_id(result.legacy) if result.legacy is not None else None,
                overall=config_id(overall),
                heldout_r=heldout_r,
                heldout_n=len(heldout),
                training_n_groups=len({fold_of_pair[t[0]] for t in training}),
            )
        )
    return outcomes, dict(frequencies), undefined
