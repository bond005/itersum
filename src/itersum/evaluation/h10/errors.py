"""H10-D6a: stage errors and CLI exit codes.

Коды выхода: 0 — успех, 2 — некорректный ввод или права, 3 — бюджет/внешний
сбой, 4 — нарушение целостности, 5 — нет допустимого выбора (H10-execution D6a).
"""

from __future__ import annotations


class H10Error(Exception):
    """Базовая ошибка стадий H10; неклассифицированные исключения дают код 4."""

    exit_code = 4


class InvalidInputError(H10Error):
    """Некорректный ввод или права (код 2)."""

    exit_code = 2


class BudgetError(H10Error):
    """Исчерпан бюджет или внешний сбой (код 3)."""

    exit_code = 3


class IntegrityError(H10Error):
    """Нарушена целостность данных или протокола (код 4)."""

    exit_code = 4


class NoEligibleChoiceError(H10Error):
    """Нет допустимого выбора конфигурации (код 5)."""

    exit_code = 5


def exit_code_for(exc: BaseException) -> int:
    """Код выхода для исключения; неклассифицированное — 4 (целостность)."""
    if isinstance(exc, H10Error):
        return exc.exit_code
    return 4
