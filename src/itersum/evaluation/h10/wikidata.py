"""H10-D3a: чтение ``page_props.sql.gz`` Википедии → отображение page_id → QID.

Нужно только свойство ``wikibase_item``; файл читается потоком, в память
попадает лишь словарь пар. Формат — SQL-дамп INSERT INTO `page_props` VALUES
(page_id, propname, value), (...).
"""

from __future__ import annotations

import gzip
import re
from pathlib import Path

from itersum.evaluation.h10.errors import InvalidInputError

_PAIR = re.compile(r"\((\d+),'wikibase_item','(Q\d+)'\)")


def load_page_props(path: Path) -> dict[int, str]:
    """Прочитать пары page_id → QID из page_props.sql.gz (wikibase_item)."""
    try:
        handle = gzip.open(path, "rt", encoding="utf-8", errors="replace")
    except OSError as exc:
        raise InvalidInputError(f"cannot open page_props {path}: {exc}") from exc
    qids: dict[int, str] = {}
    with handle:
        for line in handle:
            for match in _PAIR.finditer(line):
                qids[int(match.group(1))] = match.group(2)
    return qids
