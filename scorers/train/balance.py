"""F1-D6/D7: length-balancing of labeled rows before the dataset export.

The goal: a learner must not recover the label from the text length alone.
The balancing:

1. caps the corpus at `max_words` words per sentence (longer rows are
   dropped), which removes the deterministic long tail of concatenated
   synthetic sentences;
2. flattens each word-count bin to the global positive share: the majority
   class is trimmed (earlier rows are kept) until the bin's share reaches
   the global share as closely as integers allow. The band
   ``[share - margin, share + margin]`` remains the acceptance check.
3. `protected` rows (e.g. the balanced synthetic agreement pairs, F1-D7) are
   never trimmed by the bin balancing — the block keeps its by-construction
   share; only unprotected rows of the majority class are removed.

Everything is deterministic: rows are processed in their original order and
trimming keeps prefixes of the unprotected class sequence within a bin.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from itersum.exceptions import InvalidConfigError

LENGTH_BINS: tuple[tuple[int, int], ...] = (
    (3, 4),
    (5, 6),
    (7, 9),
    (10, 14),
    (15, 21),
    (22, 30),
    (31, 45),
    (46, 60),
)
DEFAULT_MAX_WORDS = 60
DEFAULT_MARGIN = 0.05
MIN_BIN_SIZE = 20


def words_of(text: str) -> int:
    """Число слов (по пробелам), как в остальном пайплайне F1."""
    return len(text.split())


def bin_of(words: int) -> int | None:
    """Индекс бина в ``LENGTH_BINS`` или ``None``, если длина вне всех бинов."""
    for index, (low, high) in enumerate(LENGTH_BINS):
        if low <= words <= high:
            return index
    return None


def balance_rows(
    rows: Sequence[dict[str, Any]],
    max_words: int = DEFAULT_MAX_WORDS,
    margin: float = DEFAULT_MARGIN,
    passes: int = 2,
    protected: Sequence[bool] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Отобрать строки для датасета (F1-D6/D7).

    ``rows``: последовательность записей с полями ``text`` и ``label``
    (жёсткая 0/1). ``protected``: флаги строк, которые тримминг по бинам не
    трогает (кап длины действует на всех). Возвращает отобранные записи в
    исходном порядке и отчёт.
    """
    if not 0.0 < margin < 0.5:
        raise InvalidConfigError(f"balance_rows: margin must be in (0, 0.5), got {margin}")
    if max_words < 1:
        raise InvalidConfigError(f"balance_rows: max_words must be >= 1, got {max_words}")
    if passes < 1:
        raise InvalidConfigError(f"balance_rows: passes must be >= 1, got {passes}")
    if protected is None:
        protected = [False] * len(rows)
    if len(protected) != len(rows):
        raise InvalidConfigError(
            f"balance_rows: protected has {len(protected)} flags for {len(rows)} rows"
        )

    capped: list[dict[str, Any]] = []
    capped_flags: list[bool] = []
    for row, flag in zip(rows, protected, strict=True):
        label = int(row["label"])
        if label not in (0, 1):
            raise InvalidConfigError(f"balance_rows: label must be 0/1, got {label!r}")
        if words_of(str(row["text"])) <= max_words:
            capped.append(row)
            capped_flags.append(bool(flag))

    kept = list(capped)
    kept_flags = list(capped_flags)
    first_report: dict[str, Any] | None = None
    last_report: dict[str, Any] = {}
    for _ in range(passes):
        kept, kept_flags, last_report = _trim_pass(kept, kept_flags, margin)
        if first_report is None:
            first_report = last_report
    # Доводка до стабилизации: после каждого тримминга глобальная доля
    # сдвигается, поэтому повторяем с обновлённой целью, пока состав не
    # перестанет меняться (сходимость геометрическая).
    for _ in range(20):
        before = len(kept)
        kept, kept_flags, last_report = _trim_pass(kept, kept_flags, margin)
        if len(kept) == before:
            break

    report: dict[str, Any] = {
        "first_pass": first_report,
        "last_pass": last_report,
        "before": _share_report(capped),
        "after": _share_report(kept),
        "capped_rows": len(rows) - len(capped),
        "kept_rows": len(kept),
        "protected_rows": sum(1 for flag in kept_flags if flag),
    }
    return kept, report


def _trim_pass(
    rows: list[dict[str, Any]],
    flags: list[bool],
    margin: float,
) -> tuple[list[dict[str, Any]], list[bool], dict[str, Any]]:
    """Один проход: бины выравниваются к глобальной доле триммингом
    незащищённых строк мажоритарного класса; бины, которые нельзя привести
    в полосу, выбрасываются целиком (кроме защищённых строк, которые
    сохраняются)."""
    target = _share_of(rows)
    low, high = target - margin, target + margin

    by_bin: list[list[tuple[dict[str, Any], bool]]] = [[] for _ in LENGTH_BINS]
    outside: list[tuple[dict[str, Any], bool]] = []
    for row, flag in zip(rows, flags, strict=True):
        index = bin_of(words_of(str(row["text"])))
        if index is None:
            outside.append((row, flag))
        else:
            by_bin[index].append((row, flag))

    kept: list[dict[str, Any]] = []
    kept_flags: list[bool] = []
    bin_report: dict[str, dict[str, float]] = {}
    for index, group in enumerate(by_bin):
        positive = [(row, flag) for row, flag in group if int(row["label"]) == 1]
        negative = [(row, flag) for row, flag in group if int(row["label"]) == 0]
        pos, neg = len(positive), len(negative)
        size = pos + neg
        before = pos / size if size else 0.0
        if size < MIN_BIN_SIZE:
            # Крошечный бин невозможно сбалансировать целыми числами;
            # защищённые строки всё равно сохраняем.
            bin_report[str(LENGTH_BINS[index])] = {
                "size": size, "share_before": before, "share_after": None, "dropped": True,
            }
            for row, flag in group:
                if flag:
                    kept.append(row)
                    kept_flags.append(True)
            continue
        keep_pos = pos
        keep_neg = neg
        if before > target + 1e-9:
            keep_pos = _trim_majority(positive, target, other=neg)
        elif before < target - 1e-9:
            keep_neg = _trim_majority(negative, 1.0 - target, other=pos)
        total_kept = keep_pos + keep_neg
        after = keep_pos / total_kept if total_kept else 0.0
        if not (low - 1e-9 <= after <= high + 1e-9):
            # Недостижимо целыми числами (или не хватило незащищённых строк);
            # защищённые строки сохраняем, остальное выкидываем.
            bin_report[str(LENGTH_BINS[index])] = {
                "size": size, "share_before": before, "share_after": None, "dropped": True,
            }
            for row, flag in group:
                if flag:
                    kept.append(row)
                    kept_flags.append(True)
            continue
        bin_report[str(LENGTH_BINS[index])] = {
            "size": size,
            "share_before": before,
            "share_after": after,
            "kept": total_kept,
        }
        # Незащищённые строки класса, оставленные триммингом (защищённые
        # сохраняются все — F1-D7).
        pos_unprotected = keep_pos - sum(1 for _, flag in positive if flag)
        neg_unprotected = keep_neg - sum(1 for _, flag in negative if flag)
        for row, flag in group:
            if int(row["label"]) == 1:
                if flag or pos_unprotected > 0:
                    if not flag:
                        pos_unprotected -= 1
                    kept.append(row)
                    kept_flags.append(flag)
            else:
                if flag or neg_unprotected > 0:
                    if not flag:
                        neg_unprotected -= 1
                    kept.append(row)
                    kept_flags.append(flag)
    # Строки вне бинов: защищённые сохраняем (например, шаблоны короче 3 слов
    # сюда не попадают, но кап длины уже прошёл).
    for row, flag in outside:
        if flag:
            kept.append(row)
            kept_flags.append(True)

    report: dict[str, Any] = {
        "target": target,
        "band": [low, high],
        "bins": bin_report,
    }
    return kept, kept_flags, report


def _trim_majority(
    class_rows: list[tuple[dict[str, Any], bool]],
    target_share: float,
    other: int,
) -> int:
    """Сколько строк класса оставить, чтобы его доля стала ``target_share``
    при ``other`` строках другого класса. Триммингу подлежат только
    незащищённые строки; защищённые сохраняются все (F1-D7)."""
    wanted = max(0, math.floor(other * target_share / (1.0 - target_share))) if other else 0
    if wanted >= len(class_rows):
        return len(class_rows)
    unprotected = sum(1 for _, flag in class_rows if not flag)
    protected_count = len(class_rows) - unprotected
    return max(protected_count, wanted)


def _share_of(rows: list[dict[str, Any]]) -> float:
    """Доля позитивных среди строк."""
    total = len(rows)
    if not total:
        return 0.0
    positives = sum(1 for row in rows if int(row["label"]) == 1)
    return positives / total


def _share_report(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    positives = sum(1 for row in rows if int(row["label"]) == 1)
    return {
        "rows": total,
        "positive": positives,
        "share": positives / total if total else 0.0,
    }
