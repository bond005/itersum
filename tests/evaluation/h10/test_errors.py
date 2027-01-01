"""H10-D6a: exception hierarchy and exit codes."""

from __future__ import annotations

import pytest

from itersum.evaluation.h10.errors import (
    BudgetError,
    H10Error,
    IntegrityError,
    InvalidInputError,
    NoEligibleChoiceError,
    exit_code_for,
)


def test_exit_code_mapping() -> None:
    assert exit_code_for(InvalidInputError("bad")) == 2
    assert exit_code_for(BudgetError("cost")) == 3
    assert exit_code_for(IntegrityError("dup")) == 4
    assert exit_code_for(NoEligibleChoiceError("none")) == 5


def test_unhandled_maps_to_integrity() -> None:
    assert exit_code_for(RuntimeError("boom")) == 4
    assert exit_code_for(ValueError("boom")) == 4


def test_hierarchy() -> None:
    for cls in (InvalidInputError, BudgetError, IntegrityError, NoEligibleChoiceError):
        assert issubclass(cls, H10Error)
    with pytest.raises(H10Error):
        raise NoEligibleChoiceError("none")
