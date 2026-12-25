"""F1: синтетические искажения, накрывающие хвосты шкалы учителей (F1-D1).

Для грамматики — шаблонные ломки согласования/падежа и их грамматичные
контроли; для читабельности — вырожденные тексты (словесный салат, гигантские
предложения) и чистые короткие. Генерация детерминирована (seed): смесь
корпуса воспроизводима. Искажения лишь двигают скоры учителя к хвостам —
итоговая пригодность проверяется окном доли 20–80% на выборке.
"""

from __future__ import annotations

import random

from itersum.exceptions import InvalidConfigError

# Шаблоны «подлежащее — сказуемое — дополнение» с согласованием, где ломка
# одного слова даёт грамматическую ошибку (RU/EN).
_AGREEMENT_TEMPLATES: dict[str, tuple[tuple[str, str], ...]] = {
    "ru": (
        ("Студент читает интересную книгу", "Студент читают интересную книгу"),
        ("Студенты читают интересную книгу", "Студенты читает интересную книгу"),
        ("Девочка рисует красивую картину", "Девочка рисуют красивую картину"),
        ("Мальчик купил свежий хлеб", "Мальчик купила свежий хлеб"),
        ("Учитель объясняет новую тему", "Учитель объясняют новую тему"),
        ("Врач выписал нужное лекарство", "Врач выписала нужное лекарство"),
        ("Писатель закончил новый роман", "Писатель закончила новый роман"),
        ("Инженер разработал сложный проект", "Инженер разработала сложный проект"),
        ("Собака громко лает во дворе", "Собака громко лают во дворе"),
        ("Птицы весело поют в саду", "Птицы весело поёт в саду"),
    ),
    "en": (
        ("The student reads an interesting book", "The student read an interesting book"),
        ("The students read an interesting book", "The students reads an interesting book"),
        ("The girl draws a beautiful picture", "The girl draw a beautiful picture"),
        ("The doctor prescribed the right medicine", "The doctor prescribe the right medicine"),
        ("The writer finished a new novel", "The writer finish a new novel"),
        ("The dog barks loudly in the yard", "The dog bark loudly in the yard"),
        ("The birds sing merrily in the garden", "The birds sings merrily in the garden"),
        ("The engineer designed a complex project", "The engineer design a complex project"),
    ),
}


def agreement_controls(language: str) -> list[str]:
    """Грамматичные контроли: исходные предложения шаблонов (F1-D1)."""
    if language not in _AGREEMENT_TEMPLATES:
        raise InvalidConfigError(f"agreement_controls: unknown language {language!r}")
    return [grammatical for grammatical, _ in _AGREEMENT_TEMPLATES[language]]


def agreement_breaks(language: str) -> list[str]:
    """Ломки согласования: искажённые варианты шаблонов (F1-D1)."""
    if language not in _AGREEMENT_TEMPLATES:
        raise InvalidConfigError(f"agreement_breaks: unknown language {language!r}")
    return [broken for _, broken in _AGREEMENT_TEMPLATES[language]]


def word_salads(sentences: list[str], rng: random.Random, count: int) -> list[str]:
    """Словесный салат: перемешанные слова реальных предложений (F1-D1).

    Предложение разбивается на слова и перемешивается детерминированно;
    результат заведомо не совпадает с исходным порядком, если слов ≥ 2.
    """
    if count < 0:
        raise InvalidConfigError(f"word_salads: count must be >= 0, got {count}")
    salads: list[str] = []
    for sentence in sentences:
        words = sentence.split()
        if len(words) < 3:
            continue
        shuffled = list(words)
        rng.shuffle(shuffled)
        if shuffled == words:  # совпало с исходным — сдвиг гарантирует отличие
            shuffled = shuffled[1:] + shuffled[:1]
        salads.append(" ".join(shuffled))
        if len(salads) >= count:
            break
    return salads


def giant_sentences(
    sentences: list[str], rng: random.Random, count: int, chunk: int = 40
) -> list[str]:
    """Гигантские «предложения»: склейка многих предложений без точек (F1-D1)."""
    if count < 0 or chunk < 2:
        raise InvalidConfigError("giant_sentences: count >= 0 and chunk >= 2 expected")
    giants: list[str] = []
    pool = [sentence for sentence in sentences if sentence]
    while len(giants) < count and len(pool) >= chunk:
        rng.shuffle(pool)
        parts = [part.rstrip(".!?…") for part in pool[:chunk]]
        giants.append(", ".join(parts) + ".")
    return giants


def clean_shorts(
    sentences: list[str], rng: random.Random, count: int, max_words: int = 8
) -> list[str]:
    """Чистые короткие предложения — читабельный хвост шкалы (F1-D1)."""
    if count < 0:
        raise InvalidConfigError(f"clean_shorts: count must be >= 0, got {count}")
    short = [sentence for sentence in sentences if 2 < len(sentence.split()) <= max_words]
    if len(short) <= count:
        return list(short)
    return rng.sample(short, count)


def synthetic_batch(
    kind: str,
    language: str,
    sentences: list[str],
    seed: int,
    count: int,
) -> list[str]:
    """Детерминированная порция синтетики одного вида (F1-D1).

    ``kind``: ``agreement_breaks`` / ``agreement_controls`` / ``word_salads`` /
    ``giant_sentences`` / ``clean_shorts``.
    """
    rng = random.Random(seed)
    if kind == "agreement_breaks":
        breaks = agreement_breaks(language)
        rng.shuffle(breaks)
        return breaks[:count]
    if kind == "agreement_controls":
        controls = agreement_controls(language)
        rng.shuffle(controls)
        return controls[:count]
    if kind == "word_salads":
        return word_salads(sentences, rng, count)
    if kind == "giant_sentences":
        return giant_sentences(sentences, rng, count)
    if kind == "clean_shorts":
        return clean_shorts(sentences, rng, count)
    raise InvalidConfigError(
        f"synthetic_batch: unknown kind {kind!r}; expected one of "
        "agreement_breaks, agreement_controls, word_salads, giant_sentences, clean_shorts"
    )
