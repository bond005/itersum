"""H10-D3a: чтение ``page_props.sql.gz`` Википедии → отображение page_id → QID.

Нужно только свойство ``wikibase_item``; файл читается потоком, в память
попадает лишь словарь пар. Формат — SQL-дамп INSERT INTO `page_props` VALUES
(page_id, propname, value), (...).
"""

from __future__ import annotations

import gzip
import re
from collections.abc import Mapping
from pathlib import Path

from itersum.evaluation.h10.errors import InvalidInputError

_PAIR = re.compile(r"\((\d+),'wikibase_item','(Q\d+)'\)")


def load_page_props(path: Path) -> dict[int, str]:
    """Прочитать пары page_id → QID из page_props.sql.gz (wikibase_item)."""
    try:
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
            qids: dict[int, str] = {}
            for line in handle:
                for match in _PAIR.finditer(line):
                    qids[int(match.group(1))] = match.group(2)
    except OSError as exc:
        raise InvalidInputError(f"cannot open page_props {path}: {exc}") from exc
    return qids


def pair_qids(left: Mapping[int, str], right: Mapping[int, str]) -> list[str]:
    """QID, присутствующие в обоих словарях page_id → QID (кандидаты B)."""
    return sorted(set(left.values()) & set(right.values()), key=lambda q: int(q[1:]))
