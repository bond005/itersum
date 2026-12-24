"""Exception types of the public API (spec v1.4 §7.3, table 8)."""

from __future__ import annotations


class ItersumError(Exception):
    """Base class of all itersum exceptions."""


class BudgetViolationError(ItersumError):
    """Invariant I1 violated: prompt plus completion reserve exceeds max_input_tokens."""


class InvalidConfigError(ItersumError):
    """The configuration is invalid (type, range or cross-field constraint)."""


class EmptyInputError(ItersumError):
    """The input text is None, not a string, or whitespace-only."""


class AllCandidatesRejectedError(ItersumError):
    """All candidates of a chunk were rejected after retries were exhausted."""
