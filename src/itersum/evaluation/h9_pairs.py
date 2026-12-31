"""H9-D1: deterministic pilot/selection candidate builders.

Кандидаты разных систем и уровней качества строятся детерминированно от
фиксированного seed (без модельно-сгенерированного текста): эталон, длинные
экстрактивы, случайные предложения, пропуск факта, замена имени/числа,
отрицание, замена хвоста, чужой эталон, пустой ответ. Права источников
фиксируются в манифесте вызывающего скрипта.

Отдельные функции импортируют nltk/razdel лениво; модуль без тяжёлых
зависимостей.
"""

from __future__ import annotations

import hashlib
import random
import re
from typing import Any

# -- deterministic builders (H9-D1: varied systems and quality levels) -------

RANDOM_SEED = 42

_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")
_RU_NEGATION_PAIRS = [
    ("сообщил", "не сообщил"),
    ("заявил", "не заявлял"),
    ("приняли", "не приняли"),
    ("утвердили", "не утвердили"),
    ("победил", "проиграл"),
    ("увеличился", "сократился"),
    ("увеличила", "сократила"),
    ("вырос", "снизился"),
    ("выросла", "снизилась"),
]
_EN_NEGATION_PAIRS = [
    ("approved", "rejected"),
    ("won", "lost"),
    ("increased", "decreased"),
    ("agreed", "refused"),
    ("confirmed", "denied"),
    ("opened", "closed"),
]


def sentences(text: str, lang: str) -> list[str]:
    """Предложения для сборщиков (nltk для EN, razdel для RU)."""
    if lang == "ru":
        from razdel import sentenize

        return [sentence.text for sentence in sentenize(text)]
    import nltk

    return [sentence.strip() for sentence in nltk.sent_tokenize(text) if sentence.strip()]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_lead(document: str, lang: str, word_limit: int) -> str:
    """Экстрактивная система «первые N слов» (префикс-базовый уровень)."""
    words = document.split()
    return " ".join(words[:word_limit])


def build_random_sentences(document: str, lang: str, count: int, rng: random.Random) -> str:
    parts = sentences(document, lang)
    if len(parts) <= count:
        return " ".join(parts)
    chosen = rng.sample(parts, count)
    order = sorted(parts.index(part) for part in chosen)
    return " ".join(parts[index] for index in order)


def build_drop_fact(reference: str, lang: str, rng: random.Random) -> str:
    """Пропуск факта: эталон без одного «фактового» предложения (с числом или именем)."""
    parts = sentences(reference, lang)
    if len(parts) < 2:
        return ""
    factual = [index for index, part in enumerate(parts) if _NUMBER_RE.search(part)]
    pool = factual or list(range(len(parts)))
    drop = rng.choice(pool)
    return " ".join(part for index, part in enumerate(parts) if index != drop)


def build_swap_name(reference: str, lang: str, document: str, rng: random.Random) -> str:
    """Замена имени: берём другое имя из документа (заглавные слова-кандидаты)."""
    names = sorted(
        {
            token.strip(".,;:()\"'")
            for token in document.split()
            if token[:1].isupper() and len(token) > 1 and token.isalpha()
        }
    )
    if not names:
        return reference
    source = next((name for name in names if name in reference), None)
    if source is None:
        return reference
    replacement = rng.choice([name for name in names if name != source] or names)
    return reference.replace(source, replacement)


def build_swap_number(reference: str, lang: str, rng: random.Random) -> str:
    """Замена числа: удваиваем первое число эталона."""
    match = _NUMBER_RE.search(reference)
    if match is None:
        return reference
    value = match.group(0).replace(",", ".")
    try:
        doubled = str(float(value) * 2)
    except ValueError:
        return reference
    return reference[: match.start()] + doubled + reference[match.end() :]


def build_negate(reference: str, lang: str) -> str:
    """Отрицание: первая подходящая пара слов (RU/EN-списки выше)."""
    pairs = _RU_NEGATION_PAIRS if lang == "ru" else _EN_NEGATION_PAIRS
    lowered = reference.lower()
    for positive, negative in pairs:
        index = lowered.find(positive)
        if index != -1:
            end = index + len(positive)
            return reference[:index] + negative + reference[end:]
    return reference


def build_tail_swap(reference: str, lang: str, document: str, rng: random.Random) -> str:
    """Изменение конца: последнее предложение эталона заменяем предложением
    из середины документа (проверка хвоста после позиции 512, H9-D3)."""
    ref_parts = sentences(reference, lang)
    doc_parts = sentences(document, lang)
    if not ref_parts or not doc_parts:
        return reference
    middle = doc_parts[len(doc_parts) // 2]
    return " ".join(ref_parts[:-1] + [middle])


def build_fabricated(other_reference: str) -> str:
    """Выдуманный ответ: эталон чужого документа (факты не подтверждаются)."""
    return other_reference


BUILDERS: dict[str, Any] = {
    "r": lambda doc, ref, lang, rng, **kw: ref,
    "lead510": lambda doc, ref, lang, rng, **kw: build_lead(doc, lang, 510),
    "lead8190": lambda doc, ref, lang, rng, **kw: build_lead(doc, lang, 8190),
    "rand3": lambda doc, ref, lang, rng, **kw: build_random_sentences(doc, lang, 3, rng),
    "drop_fact": lambda doc, ref, lang, rng, **kw: build_drop_fact(ref, lang, rng),
    "swap_name": lambda doc, ref, lang, rng, **kw: build_swap_name(ref, lang, doc, rng),
    "swap_number": lambda doc, ref, lang, rng, **kw: build_swap_number(ref, lang, rng),
    "negate": lambda doc, ref, lang, rng, **kw: build_negate(ref, lang),
    "tail_swap": lambda doc, ref, lang, rng, **kw: build_tail_swap(ref, lang, doc, rng),
    "fabricated": lambda doc, ref, lang, rng, other_ref="", **kw: build_fabricated(other_ref),
    "empty": lambda doc, ref, lang, rng, **kw: "",
}


def build_candidates(
    doc_id: str, document: str, reference: str, lang: str, other_reference: str = ""
) -> list[dict[str, str]]:
    """Все кандидаты пилота: детерминированно от seed 42 (H9-D1)."""
    rng = random.Random(RANDOM_SEED)
    rows: list[dict[str, str]] = []
    for builder_id, builder in BUILDERS.items():
        candidate = builder(
            doc=document,
            ref=reference,
            lang=lang,
            rng=rng,
            other_ref=other_reference,
        )
        rows.append(
            {
                "doc_id": doc_id,
                "lang": lang,
                "cand_id": builder_id,
                "system": builder_id,
                "document": document,
                "reference": reference,
                "candidate": candidate,
                "cand_sha256": sha256_text(candidate),
                "doc_sha256": sha256_text(document),
                "ref_sha256": sha256_text(reference),
            }
        )
    return rows


