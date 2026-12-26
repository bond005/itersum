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


_SHORT_VOCAB: dict[str, dict[str, object]] = {
    "en": {
        "nouns": [
            "cat", "dog", "bird", "tree", "book", "river", "house", "child",
            "song", "road", "star", "fish", "moon", "fire", "rain", "wind",
            "door", "garden", "letter", "train",
        ],
        # verbs[i] — форма 3-го лица ед.ч., verbs_base[i] — её базовая форма;
        # пара по индексу даёт минимальную ломку согласования.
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
        # согласование с прилагательными и глаголами не ломается.
        "nouns": [
            "кот", "пёс", "дом", "лес", "сад", "мост", "стол", "мяч", "дождь",
            "ветер", "сын", "брат", "ученик", "писатель", "инженер", "врач",
            "поэт", "трамвай", "поезд", "корабль",
        ],
        # (3-е л. ед.ч., 3-е л. мн.ч.) одного глагола — минимальная ломка
        # согласования подлежащего со сказуемым.
        "verbs_sg_pl": [
            ("спит", "спят"), ("бежит", "бегут"), ("поёт", "поют"),
            ("читает", "читают"), ("пишет", "пишут"), ("прыгает", "прыгают"),
            ("растёт", "растут"), ("молчит", "молчат"), ("работает", "работают"),
            ("мечтает", "мечтают"), ("ждёт", "ждут"), ("играет", "играют"),
            ("рисует", "рисуют"), ("думает", "думают"),
        ],
        # (1-е л. мн.ч., 3-е л. ед.ч.) — ломка согласования с «Мы»/«Он».
        "verbs_1pl_3sg": [
            ("читаем", "читает"), ("пишем", "пишет"), ("видим", "видит"),
            ("строим", "строит"), ("рисуем", "рисует"), ("поём", "поёт"),
            ("любим", "любит"), ("знаем", "знает"),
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


def short_pairs(
    language: str, rng: random.Random, count: int
) -> list[tuple[str, str]]:
    """Минимальные пары «грамматичное / ломка согласования» (3–8 слов) — F1-D7.

    Каждая пара отличается ровно одной морфемой (формой глагола или
    вспомогательного слова), поэтому блок сбалансирован по построению, а
    сигнал метки — чистая морфология согласования, инвариантная к длине и
    источнику. Для RU все существительные — мужского рода в именительном
    падеже, поэтому ломается только согласование подлежащего со сказуемым.
    Комбинации детерминированы (фиксированный словарь, перемешивание rng);
    если пул меньше `count`, возвращаются все пары.
    """
    if language not in _SHORT_VOCAB:
        raise InvalidConfigError(f"short_pairs: unknown language {language!r}")
    if count < 0:
        raise InvalidConfigError(f"short_pairs: count must be >= 0, got {count}")
    if count == 0:
        return []
    vocab = _SHORT_VOCAB[language]
    pairs: list[tuple[str, str]] = []
    if language == "en":
        nouns = vocab["nouns"]
        verbs = vocab["verbs"]
        verbs_base = vocab["verbs_base"]
        adjectives = vocab["adjectives"]
        assert isinstance(nouns, list) and isinstance(verbs, list)
        assert isinstance(verbs_base, list) and isinstance(adjectives, list)
        for noun in nouns:
            for verb, base in zip(verbs, verbs_base, strict=True):
                pairs.append((f"The {noun} {verb}.", f"The {noun} {base}."))
        for adj, noun, verb, base in (
            (a, n, v, b)
            for a in adjectives for n in nouns
            for v, b in zip(verbs, verbs_base, strict=True)
        ):
            pairs.append(
                (f"A {adj} {noun} {verb} quietly.", f"A {adj} {noun} {base} quietly.")
            )
        for noun, verb, base, noun2 in (
            (n, v, b, n2)
            for n in nouns for n2 in nouns
            for v, b in zip(verbs, verbs_base, strict=True)
        ):
            if noun != noun2:
                pairs.append(
                    (f"The {noun} {verb} in the {noun2}.",
                     f"The {noun} {base} in the {noun2}.")
                )
        for verb, base in zip(verbs, verbs_base, strict=True):
            pairs.append((f"We {base} every day.", f"We {verb} every day."))
        for verb, base, noun in (
            (v, b, n)
            for v, b in zip(verbs, verbs_base, strict=True) for n in nouns
        ):
            pairs.append((f"They {base} in the {noun}.", f"They {verb} in the {noun}."))
        for adj, noun in ((a, n) for a in adjectives for n in nouns):
            pairs.append((f"It is a {adj} {noun}.", f"It are a {adj} {noun}."))
        for noun, verb, base in (
            (n, v, b)
            for n in nouns for v, b in zip(verbs, verbs_base, strict=True)
        ):
            pairs.append((f"My {noun} {verb} outside.", f"My {noun} {base} outside."))
        for noun, verb, base, noun2 in (
            (n, v, b, n2)
            for n in nouns for n2 in nouns
            for v, b in zip(verbs, verbs_base, strict=True)
        ):
            if noun != noun2:
                pairs.append(
                    (f"The {noun} and the {noun2} {base}.",
                     f"The {noun} and the {noun2} {verb}.")
                )
    else:
        nouns = vocab["nouns"]
        sg_pl = vocab["verbs_sg_pl"]
        one_three = vocab["verbs_1pl_3sg"]
        objects = vocab["objects"]
        locatives = vocab["locatives"]
        adjectives = vocab["adjectives"]
        assert isinstance(nouns, list) and isinstance(sg_pl, list)
        assert isinstance(one_three, list) and isinstance(objects, list)
        assert isinstance(locatives, list) and isinstance(adjectives, list)
        for adj, noun, sg, pl in (
            (a, n, s, p)
            for a in adjectives for n in nouns for s, p in sg_pl
        ):
            pairs.append((f"{adj.capitalize()} {noun} {sg}.", f"{adj.capitalize()} {noun} {pl}."))
        for noun, sg, pl, loc in (
            (n, s, p, loc) for n in nouns for s, p in sg_pl for loc in locatives
        ):
            pairs.append((f"{noun.capitalize()} {sg} {loc}.", f"{noun.capitalize()} {pl} {loc}."))
        for one, three, obj in (
            (o, t, x) for o, t in one_three for x in objects
        ):
            pairs.append((f"Мы {one} {obj}.", f"Мы {three} {obj}."))
        for three, one, obj in (
            (t, o, x) for t, o in ((t, o) for o, t in one_three) for x in objects
        ):
            pairs.append((f"Он {three} {obj}.", f"Он {one} {obj}."))
        for sg, pl, loc in ((s, p, loc) for s, p in sg_pl for loc in locatives):
            pairs.append((f"Дети {pl} {loc}.", f"Дети {sg} {loc}."))
        for adj, noun, sg, pl, loc in (
            (a, n, s, p, loc)
            for a in adjectives for n in nouns for s, p in sg_pl for loc in locatives
        ):
            pairs.append(
                (f"{adj.capitalize()} {noun} {sg} {loc}.",
                 f"{adj.capitalize()} {noun} {pl} {loc}.")
            )
    rng.shuffle(pairs)
    unique: list[tuple[str, str]] = []
    seen: set[str] = set()
    for good, broken in pairs:
        if good in seen or broken in seen:
            continue
        seen.add(good)
        seen.add(broken)
        unique.append((good, broken))
        if len(unique) >= count:
            break
    return unique


def short_controls(language: str, rng: random.Random, count: int) -> list[str]:
    """Грамматичные половины минимальных пар (F1-D7)."""
    return [good for good, _ in short_pairs(language, rng, count)]


def short_breaks(language: str, rng: random.Random, count: int) -> list[str]:
    """Ломки согласования — вторые половины минимальных пар (F1-D7)."""
    return [broken for _, broken in short_pairs(language, rng, count)]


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
