#!/usr/bin/env python3
"""H9-D1: build the pilot triples (document D, candidate C, reference R).

RU documents come from ``data/gazeta_sample.jsonl`` (IlyaGusev/gazeta,
MIT-licensed; the sample was frozen by E7-D1). EN documents come from
CNN/DailyMail 3.0.0 (research use only — texts are never redistributed).
Candidates are deterministic perturbations and extractive baselines of varied
quality, all reproducible from a fixed seed; no model-generated text enters
the pilot, so no judge can leak into the candidates (H9-D1).

Output: ``data/h9-pilot/pairs.jsonl`` — one row per candidate with source
hashes, builder identity and the document hash. Lengths are computed in a
separate step (H9-D1 item 3) because the GTE tokenizer is a model dependency.

Русские инструкции сборщиков и английские — парой; комментарии двуязычные.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path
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


# -- sources (H9-D1 item 1: sources, permissions, hashes) ---------------------


def load_ru_documents(gazeta_path: Path, indices: list[int]) -> list[dict[str, str]]:
    """RU-документы из замороженного образца Gazeta (E7-D1)."""
    by_index: dict[int, dict[str, str]] = {}
    for line in gazeta_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        by_index[int(row["index"])] = {
            "doc_id": f"gazeta-{row['index']}",
            "document": row["text"],
            "reference": row["summary"],
            "lang": "ru",
            "source": "IlyaGusev/gazeta (MIT), E7-D1 frozen sample",
        }
    missing = [index for index in indices if index not in by_index]
    if missing:
        raise ValueError(f"gazeta indices not found: {missing}")
    return [by_index[index] for index in indices]


def fetch_en_documents(
    src_url: str,
    tgt_url: str,
    indices: list[int],
    cache_dir: Path,
    range_bytes: int = 400_000,
) -> list[dict[str, str]]:
    """EN-документы Multi-News (alexfabbri/multi_news) по range-запросу.

    Лицензия «other»: исследовательское использование без перепубликации
    текстов (H9-D1). Артефакт ``NEWLINE_CHAR`` заменяется на перевод строки.
    """
    import urllib.request

    src_file = cache_dir / "multi_news_test.src.head"
    tgt_file = cache_dir / "multi_news_test.tgt.head"
    cache_dir.mkdir(parents=True, exist_ok=True)

    def fetch(url: str, target: Path, size: int) -> None:
        if target.exists():
            return
        request = urllib.request.Request(url, headers={"Range": f"bytes=0-{size - 1}"})
        with urllib.request.urlopen(request, timeout=120) as response:
            target.write_bytes(response.read())

    fetch(src_url, src_file, range_bytes)
    fetch(tgt_url, tgt_file, range_bytes)
    src_lines = src_file.read_text(encoding="utf-8").splitlines()
    tgt_lines = tgt_file.read_text(encoding="utf-8").splitlines()
    if len(src_lines) != len(tgt_lines):
        # последняя строка могла обрезаться range-запросом
        count = min(len(src_lines), len(tgt_lines))
        src_lines, tgt_lines = src_lines[:count], tgt_lines[:count]
    result: list[dict[str, str]] = []
    for index in indices:
        if index >= len(src_lines):
            raise ValueError(f"multi_news line {index} not in the fetched window")
        document = src_lines[index].replace("NEWLINE_CHAR", "\n").strip()
        reference = tgt_lines[index].strip()
        result.append(
            {
                "doc_id": f"multinews-{index}",
                "document": document,
                "reference": reference,
                "lang": "en",
                "source": "alexfabbri/multi_news (research use only)",
            }
        )
    return result


# -- manifest ----------------------------------------------------------------


def write_pairs(
    pairs: list[dict[str, str]],
    output: Path,
    manifest: dict[str, Any],
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in pairs:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest_path = output.with_name(output.name.replace(".jsonl", ".meta.json"))
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="H9-D1: pilot triple builder")
    parser.add_argument("--gazeta", default="data/gazeta_sample.jsonl")
    parser.add_argument("--output", default="data/h9-pilot/pairs.jsonl")
    parser.add_argument(
        "--ru-indices", default="19,21,27,33", help="Gazeta sample indices"
    )
    parser.add_argument(
        "--en-src",
        default=(
            "https://huggingface.co/datasets/alexfabbri/multi_news/resolve/"
            "main/data/test.src.cleaned"
        ),
    )
    parser.add_argument(
        "--en-tgt",
        default=(
            "https://huggingface.co/datasets/alexfabbri/multi_news/resolve/"
            "main/data/test.tgt"
        ),
    )
    parser.add_argument("--en-indices", default="1,7,23,41")
    parser.add_argument("--en-cache", default="data/h9-pilot")
    args = parser.parse_args()

    ru_indices = [int(value) for value in args.ru_indices.split(",")]
    en_indices = [int(value) for value in args.en_indices.split(",")]
    ru_docs = load_ru_documents(Path(args.gazeta), ru_indices)
    en_docs = fetch_en_documents(
        args.en_src, args.en_tgt, en_indices, Path(args.en_cache)
    )

    pairs: list[dict[str, str]] = []
    for language, docs in (("ru", ru_docs), ("en", en_docs)):
        for position, doc in enumerate(docs):
            other_reference = docs[(position + 1) % len(docs)]["reference"]
            pairs.extend(
                build_candidates(
                    doc["doc_id"],
                    doc["document"],
                    doc["reference"],
                    language,
                    other_reference=other_reference,
                )
            )

    manifest = {
        "builder": "scripts/h9_build_pilot.py",
        "seed": RANDOM_SEED,
        "ru": {
            "source": "IlyaGusev/gazeta (MIT), data/gazeta_sample.jsonl",
            "indices": ru_indices,
            "permission": "MIT; sending texts to the judge is inference, not redistribution",
        },
        "en": {
            "source": "alexfabbri/multi_news (license 'other', research use only)",
            "indices": en_indices,
            "permission": "research use only; texts are not redistributed",
            "cache_dir": args.en_cache,
        },
        "pairs": len(pairs),
        "builders": sorted(BUILDERS),
        "random_seed": RANDOM_SEED,
    }
    write_pairs(pairs, Path(args.output), manifest)
    print(f"wrote {len(pairs)} pairs to {args.output}")


if __name__ == "__main__":
    main()
