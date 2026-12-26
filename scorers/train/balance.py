"""F1-D6: length-balancing of labeled rows before the dataset export.

The goal: a learner must not recover the label from the text length alone.
Two controls enforce this:

1. the corpus is capped at `max_words` words per sentence (longer rows are
   dropped), which removes the deterministic long tail of concatenated
   synthetic sentences;
2. within each word-count bin the majority class is trimmed (earlier rows are
   kept) until the bin's positive share falls into
   ``[share - margin, share + margin]`` around the global share computed
   after the cap.

Everything is deterministic: rows are processed in their original order and
trimming keeps prefixes of the class sequence within a bin.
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
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Отобрать строки для датасета (F1-D6).

    ``rows``: последовательность записей с полями ``text`` и ``label``
    (жёсткая 0/1). Возвращает отобранные записи в исходном порядке и отчёт
    (глобальная доля до/после, по каждому бину — размер и доля до/после).
    """
    if not 0.0 < margin < 0.5:
        raise InvalidConfigError(f"balance_rows: margin must be in (0, 0.5), got {margin}")
    if max_words < 1:
        raise InvalidConfigError(f"balance_rows: max_words must be >= 1, got {max_words}")
    if passes < 1:
        raise InvalidConfigError(f"balance_rows: passes must be >= 1, got {passes}")

    capped: list[dict[str, Any]] = []
    for row in rows:
        label = int(row["label"])
        if label not in (0, 1):
            raise InvalidConfigError(f"balance_rows: label must be 0/1, got {label!r}")
        if words_of(str(row["text"])) <= max_words:
            capped.append(row)

    report: dict[str, Any] = {"first_pass": None, "last_pass": None}
    kept = list(capped)
    first_report = None
    last_report: dict[str, Any] = {}
    for _ in range(passes):
        kept, last_report = _trim_pass(kept, margin)
        if first_report is None:
            first_report = last_report
    # Доводка: фиксируем полосу вокруг текущей доли и триммим до стабилизации,
    # иначе бины остаются на границе полосы предыдущего прохода, а финальная
    # доля уплывает на величину тримминга. Сходимость геометрическая, целые
    # числа останавливают её за считанные проходы.
    for _ in range(20):
        fixed_share = _share_of(kept)
        before = len(kept)
        kept, last_report = _trim_pass(
            kept, margin, fixed_band=(fixed_share - margin, fixed_share + margin)
        )
        if len(kept) == before:
            break
    report["first_pass"] = first_report
    report["last_pass"] = last_report
    # Доля «до» считается после отбраковки по длине, но до тримминга.
    report["before"] = _share_report(capped)
    report["after"] = _share_report(kept)
    report["capped_rows"] = len(rows) - len(capped)
    report["kept_rows"] = len(kept)
    return kept, report


def _trim_pass(
    rows: list[dict[str, Any]],
    margin: float,
    fixed_band: tuple[float, float] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Один проход тримминга: бины, чья доля вышла за полосу вокруг
    глобальной доли, теряют избыток мажоритарного класса (первые строки
    класса в бине сохраняются). При ``fixed_band`` полоса не пересчитывается
    из доли строк, а берётся заданной (доводочные проходы)."""
    share = _share_of(rows)
    if fixed_band is None:
        low, high = share - margin, share + margin
    else:
        low, high = fixed_band

    by_bin: list[list[dict[str, Any]]] = [[] for _ in LENGTH_BINS]
    for row in rows:
        index = bin_of(words_of(str(row["text"])))
        if index is not None:
            by_bin[index].append(row)

    kept: list[dict[str, Any]] = []
    bin_report: dict[str, dict[str, float]] = {}
    for index, group in enumerate(by_bin):
        positive_rows = [row for row in group if int(row["label"]) == 1]
        negative_rows = [row for row in group if int(row["label"]) == 0]
        positives = len(positive_rows)
        negatives = len(negative_rows)
        size = positives + negatives
        before = positives / size if size else 0.0
        if size < MIN_BIN_SIZE:
            # Крошечный бин невозможно сбалансировать целыми числами — выкидываем целиком.
            bin_report[str(LENGTH_BINS[index])] = {
                "size": size, "share_before": before, "share_after": None, "dropped": True,
            }
            continue
        keep_positives = positives
        keep_negatives = negatives
        if before > high or before < low:
            if before > high:
                lo_keep = math.ceil(negatives * low / (1.0 - low)) if negatives else 0
                hi_keep = math.floor(negatives * high / (1.0 - high)) if negatives else 0
                keep_positives = min(positives, max(lo_keep, hi_keep))
            else:
                lo_keep = math.ceil(positives * (1.0 - high) / high) if positives else 0
                hi_keep = math.floor(positives * (1.0 - low) / low) if positives else 0
                keep_negatives = min(negatives, max(lo_keep, hi_keep))
            total_kept = keep_positives + keep_negatives
            after = keep_positives / total_kept if total_kept else 0.0
            if not (low - 1e-9 <= after <= high + 1e-9):
                # Интервал допустимых целых значений пуст — бин выкидываем целиком.
                bin_report[str(LENGTH_BINS[index])] = {
                    "size": size, "share_before": before, "share_after": None, "dropped": True,
                }
                continue
        after = (
            keep_positives / (keep_positives + keep_negatives)
            if (keep_positives + keep_negatives)
            else 0.0
        )
        bin_report[str(LENGTH_BINS[index])] = {
            "size": size,
            "share_before": before,
            "share_after": after,
            "kept": keep_positives + keep_negatives,
        }
        for row in group:
            if int(row["label"]) == 1:
                if keep_positives > 0:
                    kept.append(row)
                    keep_positives -= 1
            else:
                if keep_negatives > 0:
                    kept.append(row)
                    keep_negatives -= 1
    report: dict[str, Any] = {
        "pass_share": share,
        "band": [low, high],
        "bins": bin_report,
    }
    return kept, report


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
