"""H10-D3a: сборка таблиц B-трека из курации и выписанных утверждений.

Читает ``wiki-curated.jsonl`` (100 QID с доменами, темами, независимостью),
``wiki-claims.tsv`` (утверждения с разделами), реестры Википедии (локаторы
файлов-выгрузок) и таблицы ``sources``/``split`` прогона. Пишет в корень
прогона: тексты редакций (роль ``source``, разделы с полуоткрытыми
смещениями), задачи B-трека (две на QID: EN→RU и RU→EN; ``max_qids``
ограничивает первые QID в порядке хеша — пробный прогон переводчиков на
десяти QID), ``wiki.jsonl`` (контрольные записи с утверждениями) и
``links.jsonl`` (тот же ``wiki.jsonl`` для этапа compare). Идемпотентно по
идентификаторам текстов и задач.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from itersum.evaluation.h10.canonical import canonical_sha256, sha256_hex
from itersum.evaluation.h10.errors import InvalidInputError
from itersum.evaluation.h10.stages import (
    SOURCES_OPTIONAL,
    SOURCES_REQUIRED,
    SPLIT_FIELDS,
    TASK_FIELDS,
    TEXT_FIELDS,
)
from itersum.evaluation.h10.tables import read_table


def _text_id(role: str, source_id: str, content: str) -> str:
    return canonical_sha256(
        ["text", role, [source_id], sha256_hex(content.encode("utf-8"))]
    )


def _task_id(language: str, source_id: str, edition_text_id: str) -> str:
    return canonical_sha256(["task", "B", language, source_id, edition_text_id])


def _full_text(sections: Sequence[Mapping[str, str]]) -> str:
    return "\n\n".join(str(section["text"]) for section in sections)


def _offsets(sections: Sequence[Mapping[str, str]]) -> tuple[str, list[dict[str, Any]]]:
    """Полный текст и разделы с полуоткрытыми смещениями в кодовых точках."""
    parts: list[str] = []
    offset_rows: list[dict[str, Any]] = []
    position = 0
    for index, section in enumerate(sections):
        text = str(section["text"])
        parts.append(text)
        if index < len(sections) - 1:
            parts.append("\n\n")
        offset_rows.append(
            {"id": str(section["id"]), "start": position, "end": position + len(text)}
        )
        position += len(text) + (2 if index < len(sections) - 1 else 0)
    return "".join(parts), offset_rows


def build_b_tables(
    curated: Path,
    claims: Path,
    sources: Path,
    split: Path,
    run_root: Path,
    *,
    count_tokens: Callable[[str], int],
    bins: Sequence[tuple[str, int, int]],
    max_qids: int | None = None,
    ru_register: Path | None = None,
    en_register: Path | None = None,
) -> dict[str, int]:
    """Построить тексты, задачи B, ``wiki.jsonl`` и ``links.jsonl`` (D3a).

    Возвращает счётчики: ``qids`` (всего в курации), ``trial_qids`` (вошло в
    ``max_qids``), ``texts_added``, ``tasks_added``, ``claims``.
    """
    curated_rows: list[dict[str, Any]] = [
        json.loads(line) for line in curated.read_text(encoding="utf-8").splitlines()
    ]
    claim_rows = list(csv.DictReader(claims.open("r", encoding="utf-8"), delimiter="\t"))
    claims_by_key: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in claim_rows:
        text = (row.get("claim") or "").strip()
        if not text:
            continue
        claims_by_key.setdefault((row["qid"], row["language"]), []).append(
            {"text": text, "section_id": (row.get("section_id") or "").strip()}
        )

    source_rows = read_table(sources, SOURCES_REQUIRED, SOURCES_OPTIONAL)
    split_rows = read_table(split, SPLIT_FIELDS)
    by_locator = {str(row["locator"]): row for row in source_rows}
    by_source: dict[str, dict[str, Any]] = {}
    for row in split_rows:
        for source_id in row["source_ids"]:
            by_source[str(source_id)] = row
    register_by_lang: dict[str, list[dict[str, Any]]] = {}
    for lang, path in (
        ("ru", ru_register or Path("runs/H10/data/register-wiki-ru.jsonl")),
        ("en", en_register or Path("runs/H10/data/register-wiki-en.jsonl")),
    ):
        register_by_lang[lang] = [
            json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
        ]

    texts_path = run_root / "texts.jsonl"
    tasks_path = run_root / "tasks.jsonl"
    existing_texts: dict[str, dict[str, Any]] = {}
    if texts_path.exists():
        for row in read_table(texts_path, TEXT_FIELDS, ()):
            existing_texts[str(row["text_id"])] = row
    existing_tasks: dict[str, dict[str, Any]] = {}
    if tasks_path.exists():
        for row in read_table(tasks_path, TASK_FIELDS, ()):
            existing_tasks[str(row["task_id"])] = row
    texts_out = [dict(row) for row in existing_texts.values()]
    tasks_out = [dict(row) for row in existing_tasks.values()]

    wiki_records: list[dict[str, Any]] = []
    texts_added = 0
    tasks_added = 0
    ordered = sorted(curated_rows, key=lambda row: int(row["qid"][1:]))
    for record in ordered:
        qid = record["qid"]
        edition_by_lang: dict[str, dict[str, Any]] = {}
        if max_qids is not None and len({r["qid"] for r in wiki_records}) >= max_qids:
            continue
        for lang, title in (("ru", record["ru_title"]), ("en", record["en_title"])):
            row = next(
                (r for r in register_by_lang[lang] if r.get("qid") == qid), {}
            )
            if not row:
                raise InvalidInputError(f"B: no {lang} register row for {qid}")
            source_id = str(by_locator[str(row["locator"])]["source_id"])
            extraction = json.loads(Path(row["locator"]).read_text(encoding="utf-8"))
            full_text, sections = _offsets(extraction["sections"])
            ids: dict[str, str] = {}
            for role in ("source", "reference"):
                text_id = _text_id(role, source_id, full_text)
                if text_id not in existing_texts:
                    existing_texts[text_id] = {
                        "text_id": text_id,
                        "source_ids": [source_id],
                        "language": lang,
                        "role": role,
                        "text": full_text,
                        "sha256": sha256_hex(full_text.encode("utf-8")),
                        "sections": sections,
                        "lengths": {},
                    }
                    texts_out.append(dict(existing_texts[text_id]))
                    texts_added += 1
                ids[role] = text_id
            edition_by_lang[lang] = {
                "source_id": source_id,
                "text_ids": ids,
                "title": title,
                "tokens": int(count_tokens(full_text)),
            }
        record_row = {
            "qid": qid,
            "ru_source": edition_by_lang["ru"]["source_id"],
            "en_source": edition_by_lang["en"]["source_id"],
            "dependence": record["independence"],
            "claims_ru": claims_by_key.get((qid, "ru"), []),
            "claims_en": claims_by_key.get((qid, "en"), []),
            "a": None,
            "b": None,
            "stratum": None,
            "translation_ids": [],
            "review_ids": [],
        }
        wiki_records.append(record_row)
        for lang, source_lang in (("ru", "en"), ("en", "ru")):
            edition = edition_by_lang[source_lang]
            target_edition = edition_by_lang[lang]
            target_bin = ""
            for label, low, high in bins:
                if low <= edition["tokens"] <= high:
                    target_bin = label
                    break
            if not target_bin:
                target_bin = bins[-1][0]
            group = by_source[edition["source_id"]]
            task_id = _task_id(lang, edition["source_id"], target_edition["text_ids"]["reference"])
            if task_id in existing_tasks:
                continue
            existing_tasks[task_id] = {
                "task_id": task_id,
                "track": "B",
                "task": "editions",
                "language": lang,
                "domain": record["domain"],
                "topic_id": record["topic"],
                "group_id": str(group["group_id"]),
                "split": str(group["split"]),
                "instruction": f"translate {source_lang} edition to {lang}",
                "evidence_ids": [],
                "reference_id": target_edition["text_ids"]["reference"],
                "target_bin": target_bin,
                "provenance": "editorial",
                "reserved": False,
            }
            tasks_out.append(dict(existing_tasks[task_id]))
            tasks_added += 1

    texts_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                for row in texts_out),
        encoding="utf-8",
    )
    tasks_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                for row in tasks_out),
        encoding="utf-8",
    )
    wiki_path = run_root / "wiki.jsonl"
    wiki_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                for row in wiki_records),
        encoding="utf-8",
    )
    (run_root / "links.jsonl").write_text(wiki_path.read_text(encoding="utf-8"))
    return {
        "qids": len(curated_rows),
        "trial_qids": len(wiki_records),
        "texts_added": texts_added,
        "tasks_added": tasks_added,
        "claims": sum(
            len(claims_by_key.get((r["qid"], "ru"), []))
            + len(claims_by_key.get((r["qid"], "en"), []))
            for r in wiki_records
        ),
    }
