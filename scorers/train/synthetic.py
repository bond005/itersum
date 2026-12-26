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


_SHORT_VOCAB: dict[str, dict[str, list[str]]] = {
    "en": {
        "nouns": [
            "cat", "dog", "bird", "tree", "book", "river", "house", "child",
            "song", "road", "star", "fish", "moon", "fire", "rain", "wind",
            "door", "garden", "letter", "train",
        ],
        "verbs": [
            "sleeps", "runs", "sings", "reads", "writes", "jumps", "grows",
            "falls", "shines", "flows", "walks", "laughs", "works", "dreams",
            "waits",
        ],
        "verbs_base": [
            "sleep", "run", "sing", "read", "write", "jump", "grow", "fall",
            "shine", "flow", "walk", "laugh", "work", "dream", "wait",
        ],
        "adjectives": [
            "big", "small", "old", "new", "quiet", "bright", "cold", "warm",
            "fast", "slow", "deep", "clean",
        ],
    },
    "ru": {
        # Только существительные мужского рода в именительном падеже:
        # согласование с прилагательными и глаголами 3-го лица не ломается.
        "nouns": [
            "кот", "пёс", "дом", "лес", "сад", "мост", "стол", "мяч", "дождь",
            "ветер", "сын", "брат", "ученик", "писатель", "инженер", "врач",
            "поэт", "трамвай", "поезд", "корабль",
        ],
        "verbs3sg": [
            "спит", "бежит", "поёт", "читает", "пишет", "прыгает", "растёт",
            "молчит", "работает", "мечтает", "ждёт", "играет", "рисует",
            "думает",
        ],
        "verbs1pl": [
            "читаем", "пишем", "видим", "строим", "рисуем", "поём", "любим",
            "знаем",
        ],
        "verbs3pl": [
            "играют", "поют", "бегают", "рисуют", "читают", "работают",
            "мечтают", "гуляют",
        ],
        "objects": [
            "книгу", "песню", "письмо", "дом", "мост", "мяч", "лес", "рассказ",
        ],
        "locatives": [
            "в саду", "в лесу", "в доме", "в парке", "в поле", "на мосту",
            "на столе",
        ],
        "adjectives": [
            "большой", "маленький", "старый", "новый", "тихий", "яркий",
            "быстрый", "медленный", "глубокий", "чистый", "тёплый", "весёлый",
        ],
    },
}


def short_controls(language: str, rng: random.Random, count: int) -> list[str]:
    """Шаблонные короткие грамматичные предложения (3–8 слов) — F1-D6.

    Длинный позитивный конец шкалы длин короток естественным образом, а
    короткий негативный (фрагменты, салаты) перевешивает; эти шаблоны
    пополняют короткий позитивный конец. Для RU все существительные — только
    мужского рода в именительном падеже, поэтому согласование с
    прилагательными и глаголами не ломается. Комбинации детерминированы
    (фиксированный словарь, перемешивание rng); если пул меньше `count`,
    возвращаются все.
    """
    if language not in _SHORT_VOCAB:
        raise InvalidConfigError(f"short_controls: unknown language {language!r}")
    if count < 0:
        raise InvalidConfigError(f"short_controls: count must be >= 0, got {count}")
    if count == 0:
        return []
    vocab = _SHORT_VOCAB[language]
    pool: list[str] = []
    if language == "en":
        nouns, verbs, verbs_base, adjectives = (
            vocab["nouns"], vocab["verbs"], vocab["verbs_base"], vocab["adjectives"],
        )
        for noun in nouns:
            for verb in verbs:
                pool.append(f"The {noun} {verb}.")
        for adj, noun, verb in (
            (a, n, v) for a in adjectives for n in nouns for v in verbs
        ):
            pool.append(f"A {adj} {noun} {verb} quietly.")
        for noun, verb, noun2 in (
            (n, v, n2) for n in nouns for v in verbs for n2 in nouns
        ):
            if noun != noun2:
                pool.append(f"The {noun} {verb} in the {noun2}.")
        for verb in verbs_base:
            pool.append(f"We {verb} every day.")
        for verb, noun in ((v, n) for v in verbs_base for n in nouns):
            pool.append(f"They {verb} in the {noun}.")
        for adj, noun in ((a, n) for a in adjectives for n in nouns):
            pool.append(f"It is a {adj} {noun}.")
        for noun, verb in ((n, v) for n in nouns for v in verbs):
            pool.append(f"My {noun} {verb} outside.")
        for noun, verb, noun2 in (
            (n, v, n2) for n in nouns for v in verbs_base for n2 in nouns
        ):
            if noun != noun2:
                pool.append(f"The {noun} and the {noun2} {verb}.")
    else:
        nouns, verbs3sg, verbs1pl, verbs3pl = (
            vocab["nouns"], vocab["verbs3sg"], vocab["verbs1pl"], vocab["verbs3pl"],
        )
        objects, locatives, adjectives = (
            vocab["objects"], vocab["locatives"], vocab["adjectives"],
        )
        for adj, noun, verb in (
            (a, n, v) for a in adjectives for n in nouns for v in verbs3sg
        ):
            pool.append(f"{adj.capitalize()} {noun} {verb}.")
        for noun, verb, loc in (
            (n, v, loc) for n in nouns for v in verbs3sg for loc in locatives
        ):
            pool.append(f"{noun.capitalize()} {verb} {loc}.")
        for verb, obj in ((v, o) for v in verbs1pl for o in objects):
            pool.append(f"Мы {verb} {obj}.")
        for verb, obj in ((v, o) for v in verbs3sg for o in objects):
            pool.append(f"Он {verb} {obj}.")
        for verb, loc in ((v, loc) for v in verbs3pl for loc in locatives):
            pool.append(f"Дети {verb} {loc}.")
        for adj, noun, verb, loc in (
            (a, n, v, loc)
            for a in adjectives for n in nouns for v in verbs3sg for loc in locatives
        ):
            pool.append(f"{adj.capitalize()} {noun} {verb} {loc}.")
    rng.shuffle(pool)
    unique: list[str] = []
    for sentence in pool:
        if sentence in unique:
            continue
        unique.append(sentence)
        if len(unique) >= count:
            break
    return unique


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
