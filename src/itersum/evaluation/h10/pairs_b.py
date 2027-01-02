"""H10-D3a: кандидатные пары изданий RU/EN по общим QID.

Читает два реестра Википедии (строки с ``qid``), пересекает QID, для каждой
пары открывает файлы-выгрузки и считает число слов по разделам, ``d =
log(n_ru/n_en)`` и множества внутренних ссылок (заголовков). Выпускает
``candidates.jsonl`` для курации 100 QID: строки несут qid, заголовки, число
слов, ``d``, ссылки обеих редакций. Порог сопоставимости длин (D3a:
``|d| ≤ log(1.5)``) применяет куратор; модуль только считает.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from itersum.evaluation.h10.errors import InvalidInputError
from itersum.evaluation.h10.stages import REGISTER_OPTIONAL, REGISTER_REQUIRED
from itersum.evaluation.h10.tables import read_table


def _words(text: str) -> int:
    return len(text.split())


def _load_extraction(locator: str) -> dict[str, Any]:
    try:
        data = json.loads(Path(locator).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise InvalidInputError(f"cannot read extraction {locator}: {exc}") from exc
    if not isinstance(data, dict):
        raise InvalidInputError(f"extraction {locator}: not a JSON object")
    return data


def build_b_candidates(
    ru_register: Path,
    en_register: Path,
    out: Path,
) -> dict[str, int]:
    """Пересечение QID двух реестров → ``candidates.jsonl`` (D3a)."""
    ru_rows = read_table(ru_register, REGISTER_REQUIRED, REGISTER_OPTIONAL)
    en_rows = read_table(en_register, REGISTER_REQUIRED, REGISTER_OPTIONAL)
    ru_by_qid: dict[str, dict[str, Any]] = {}
    en_by_qid: dict[str, dict[str, Any]] = {}
    for row in ru_rows:
        qid = row.get("qid")
        if isinstance(qid, str) and qid:
            ru_by_qid[qid] = row
    for row in en_rows:
        qid = row.get("qid")
        if isinstance(qid, str) and qid:
            en_by_qid[qid] = row
    common = sorted(set(ru_by_qid) & set(en_by_qid), key=lambda q: int(q[1:]))
    candidates: list[dict[str, Any]] = []
    for qid in common:
        ru = _load_extraction(str(ru_by_qid[qid]["locator"]))
        en = _load_extraction(str(en_by_qid[qid]["locator"]))
        ru_words = sum(_words(section["text"]) for section in ru.get("sections", []))
        en_words = sum(_words(section["text"]) for section in en.get("sections", []))
        if ru_words <= 0 or en_words <= 0:
            continue
        candidates.append(
            {
                "qid": qid,
                "ru_title": str(ru.get("title", "")),
                "en_title": str(en.get("title", "")),
                "ru_words": ru_words,
                "en_words": en_words,
                "d": round(math.log(ru_words / en_words), 6),
                "ru_links": sorted(set(ru.get("links", []))),
                "en_links": sorted(set(en.get("links", []))),
            }
        )
    candidates.sort(key=lambda row: row["qid"])
    out.write_text(
        "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                for row in candidates),
        encoding="utf-8",
    )
    return {"qids": len(common), "pairs": len(candidates)}
