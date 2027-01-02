"""H10-D3a: кандидатные пары изданий RU/EN по общим QID.

Читает два реестра Википедии (строки с ``qid``), пересекает QID, для каждой
пары открывает файлы-выгрузки и считает метрики скрининга (H10-corpus D3a,
редакция от 02.01.2027): число слов через ``wordpunct_tokenize``,
``d = log(n_ru/n_en)``, число абзацев, пересечение числовых/датовых токенов
и близость эмбеддингов заголовков (симметричный косинус инструкционного
энкодера ``ai-sage/Giga-Embeddings-instruct-480M-0826`` — не входит в
оцениваемый набор D5a). Выпускает ``candidates.jsonl`` для курации 100 QID.
Порог сопоставимости длин (``|d| ≤ log(1.5)``) применяет куратор; модуль
только считает метрики.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from nltk.tokenize import wordpunct_tokenize

from itersum.evaluation.h10.errors import InvalidInputError
from itersum.evaluation.h10.stages import REGISTER_OPTIONAL, REGISTER_REQUIRED
from itersum.evaluation.h10.tables import read_table

GIGA_MODEL = "ai-sage/Giga-Embeddings-instruct-480M-0826"
GIGA_REVISION = "1763d603adac8057bd6482a708001b0ed2e0a903"

_NUMERIC = re.compile(r"^\d+(?:[.,]\d+)?$")


def _words(text: str) -> int:
    return len(wordpunct_tokenize(text))


def _paragraphs(text: str) -> int:
    return len([part for part in text.split("\n\n") if part.strip()])


def _numeric_tokens(text: str) -> set[str]:
    return {token for token in wordpunct_tokenize(text) if _NUMERIC.match(token)}


def _number_overlap(left: str, right: str) -> float:
    left_set = _numeric_tokens(left)
    right_set = _numeric_tokens(right)
    if not left_set or not right_set:
        return 0.0
    return len(left_set & right_set) / len(left_set | right_set)


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    norm_left = math.sqrt(sum(value * value for value in left))
    norm_right = math.sqrt(sum(value * value for value in right))
    if not norm_left or not norm_right:
        return 0.0
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    return dot / (norm_left * norm_right)


def _default_encoder() -> Callable[[Sequence[str]], Sequence[Sequence[float]]]:
    """Ленивый энкодер заголовков (Giga-Embeddings, trust_remote_code)."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(GIGA_MODEL, revision=GIGA_REVISION, trust_remote_code=True)

    def encode(titles: Sequence[str]) -> Sequence[Sequence[float]]:
        vectors = model.encode(
            list(titles), normalize_embeddings=True, convert_to_numpy=True
        )
        return [list(map(float, vector)) for vector in vectors]

    return encode


def _load_extraction(locator: str) -> dict[str, Any]:
    try:
        data = json.loads(Path(locator).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise InvalidInputError(f"cannot read extraction {locator}: {exc}") from exc
    if not isinstance(data, dict):
        raise InvalidInputError(f"extraction {locator}: not a JSON object")
    return data


def _full_text(extraction: Mapping[str, Any]) -> str:
    sections = extraction.get("sections")
    if isinstance(sections, list):
        return "\n\n".join(
            str(section.get("text", "")) for section in sections if isinstance(section, dict)
        )
    return str(extraction.get("text", ""))


def build_b_candidates(
    ru_register: Path,
    en_register: Path,
    out: Path,
    *,
    encode: Callable[[Sequence[str]], Sequence[Sequence[float]]] | None = None,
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
    entries: list[dict[str, Any]] = []
    for qid in common:
        ru = _load_extraction(str(ru_by_qid[qid]["locator"]))
        en = _load_extraction(str(en_by_qid[qid]["locator"]))
        ru_text = _full_text(ru)
        en_text = _full_text(en)
        ru_words = _words(ru_text)
        en_words = _words(en_text)
        if ru_words <= 0 or en_words <= 0:
            continue
        entries.append(
            {
                "qid": qid,
                "ru_title": str(ru.get("title", "")),
                "en_title": str(en.get("title", "")),
                "ru_words": ru_words,
                "en_words": en_words,
                "d": round(math.log(ru_words / en_words), 6),
                "ru_paragraphs": _paragraphs(ru_text),
                "en_paragraphs": _paragraphs(en_text),
                "number_overlap": round(_number_overlap(ru_text, en_text), 6),
                "title_similarity": 0.0,
            }
        )
    if entries:
        encoder = encode if encode is not None else _default_encoder()
        ru_vectors = encoder([entry["ru_title"] for entry in entries])
        en_vectors = encoder([entry["en_title"] for entry in entries])
        for index, entry in enumerate(entries):
            entry["title_similarity"] = round(
                _cosine(ru_vectors[index], en_vectors[index]), 6
            )
    entries.sort(key=lambda row: row["qid"])
    out.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            for row in entries
        ),
        encoding="utf-8",
    )
    return {"qids": len(common), "pairs": len(entries)}
