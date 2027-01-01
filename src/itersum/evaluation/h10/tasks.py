"""H10-D4a/D2: построитель задач A-трека из реестра MTRAG.

Читает строки реестра (файлы-выгрузки MTRAG ``{task_id, instruction, history,
contexts, target}``), отображает локатор в ``source_id`` (таблица ``sources``)
и далее в ``group_id``/``split`` (таблица ``split``), сортирует кандидатов по
корзинам длины эталона (счётчик токенов GTE), берёт не более ``max_per_bin``
задач на корзину в лексикографическом порядке MTRAG ``task_id`` (квоты D2
не дополняются), и дописывает строки ``texts.jsonl`` (свидетельства с ролью
``source`` и эталон с ролью ``reference``) и ``tasks.jsonl`` (трек A,
``grounded_qa``). Идемпотентно: существующие идентификаторы пропускаются,
тот же идентификатор с другим содержимым — нарушение целостности. Домен
выводится из коллекции MTRAG через необязательный ``reference.jsonl``.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from itersum.evaluation.h10.canonical import canonical_sha256, sha256_hex
from itersum.evaluation.h10.errors import InvalidInputError
from itersum.evaluation.h10.stages import (
    REGISTER_OPTIONAL,
    REGISTER_REQUIRED,
    SOURCES_OPTIONAL,
    SOURCES_REQUIRED,
    SPLIT_FIELDS,
    TASK_FIELDS,
    TEXT_FIELDS,
    _normalize,
)
from itersum.evaluation.h10.tables import read_table

MTRAG_DOMAINS = {
    "clapnq": "wikipedia",
    "fiqa": "finance",
    "gov": "government",
    "ibmcloud": "cloud",
}

D2_BINS: tuple[tuple[str, int, int], ...] = (
    ("1-512", 1, 512),
    ("513-1024", 513, 1024),
    ("1025-2048", 1025, 2048),
    ("2049-4096", 2049, 4096),
    ("4097-8192", 4097, 8192),
)


def _extract_locator(locator: str) -> dict[str, Any]:
    """Прочитать файл-выгрузку MTRAG; ошибки — InvalidInputError."""
    path = Path(locator)
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise InvalidInputError(f"cannot read MTRAG locator {locator}: {exc}") from exc
    try:
        data = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise InvalidInputError(f"invalid MTRAG JSON in {locator}: {exc}") from exc
    if not isinstance(data, dict):
        raise InvalidInputError(f"MTRAG locator {locator}: not a JSON object")
    for field in ("task_id", "instruction", "contexts"):
        if field not in data:
            raise InvalidInputError(f"MTRAG locator {locator}: missing {field}")
    target = data.get("target")
    contexts = data.get("contexts")
    if not isinstance(contexts, list) or not contexts or not all(
        isinstance(c, dict) and isinstance(c.get("text"), str) and c["text"].strip()
        for c in contexts
    ):
        raise InvalidInputError(f"MTRAG locator {locator}: invalid contexts")
    target_text = target.get("text") if isinstance(target, dict) else target
    if not isinstance(target_text, str) or not target_text.strip():
        raise InvalidInputError(f"MTRAG locator {locator}: missing target text")
    return {
        "task_id": str(data["task_id"]),
        "instruction": str(data["instruction"]),
        "contexts": [str(c["text"]) for c in contexts],
        "target": target_text,
    }


def _text_id(role: str, source_ids: Sequence[str], content: str) -> str:
    return canonical_sha256(
        ["text", role, sorted(source_ids), sha256_hex(content.encode("utf-8"))]
    )


def build_mtrag_a_tasks(
    register: Path,
    sources: Path,
    split: Path,
    run_root: Path,
    *,
    count_tokens: Callable[[str], int],
    bins: Sequence[tuple[str, int, int]] = D2_BINS,
    max_per_bin: int = 12,
    reference: Path | None = None,
    language: str = "en",
) -> dict[str, int]:
    """Построить задачи A-трека из реестра MTRAG (D2/D4a).

    ``count_tokens`` — счётчик длины эталона (токенизатор GTE с обрамлением);
    корзина выбирается по включительным границам ``bins``, эталоны за верхней
    границей попадают в счётчик ``overflow`` и не выпускаются. Возвращает
    счётчики: ``rows`` (строк реестра), ``selected``, ``overflow``, ``failed``,
    ``skipped`` (нет источника в sources/split), ``texts_added``, ``tasks_added``.
    """
    register_rows = read_table(register, REGISTER_REQUIRED, REGISTER_OPTIONAL)
    sources_rows = read_table(sources, SOURCES_REQUIRED, SOURCES_OPTIONAL)
    split_rows = read_table(split, SPLIT_FIELDS)
    by_locator: dict[str, dict[str, Any]] = {}
    for row in sources_rows:
        by_locator[str(row["locator"])] = row
    by_source: dict[str, dict[str, Any]] = {}
    for row in split_rows:
        for source_id in row["source_ids"]:
            by_source[str(source_id)] = row
    domains: dict[str, str] = {}
    if reference is not None:
        for line in reference.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            collection = str(row.get("Collection") or "").lower()
            domain = next(
                (dom for key, dom in MTRAG_DOMAINS.items() if key in collection),
                "",
            )
            domains[str(row.get("task_id"))] = domain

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

    by_bin: dict[str, list[dict[str, Any]]] = {label: [] for label, _, _ in bins}
    overflow = 0
    failed = 0
    skipped = 0
    for row in register_rows:
        locator = str(row["locator"])
        source_row = by_locator.get(locator)
        if source_row is None or str(source_row["source_id"]) not in by_source:
            skipped += 1
            continue
        try:
            extracted = _extract_locator(locator)
        except InvalidInputError:
            failed += 1
            continue
        reference_text = _normalize(extracted["target"].encode("utf-8"))
        tokens = int(count_tokens(reference_text))
        label = ""
        for candidate, low, high in bins:
            if low <= tokens <= high:
                label = candidate
                break
        if not label:
            overflow += 1
            continue
        by_bin[label].append(
            {
                **extracted,
                "reference": reference_text,
                "locator": locator,
                "source_row": source_row,
            }
        )

    texts_out = [dict(row) for row in existing_texts.values()]
    tasks_out = [dict(row) for row in existing_tasks.values()]
    selected = 0
    texts_added = 0
    tasks_added = 0
    for _label, candidates in by_bin.items():
        ordered = sorted(candidates, key=lambda entry: str(entry["task_id"]))[:max_per_bin]
        for entry in ordered:
            selected += 1
            source_id = str(entry["source_row"]["source_id"])
            group = by_source[source_id]
            evidence_ids: list[str] = []
            for context in entry["contexts"]:
                content = _normalize(context.encode("utf-8"))
                text_id = _text_id("source", [source_id], content)
                if text_id not in existing_texts:
                    existing_texts[text_id] = {
                        "text_id": text_id,
                        "source_ids": [source_id],
                        "language": language,
                        "role": "source",
                        "text": content,
                        "sha256": sha256_hex(content.encode("utf-8")),
                        "sections": [],
                        "lengths": {},
                    }
                    texts_out.append(dict(existing_texts[text_id]))
                    texts_added += 1
                evidence_ids.append(text_id)
            reference_id = _text_id("reference", [source_id], entry["reference"])
            if reference_id not in existing_texts:
                existing_texts[reference_id] = {
                    "text_id": reference_id,
                    "source_ids": [source_id],
                    "language": language,
                    "role": "reference",
                    "text": entry["reference"],
                    "sha256": sha256_hex(entry["reference"].encode("utf-8")),
                    "sections": [],
                    "lengths": {},
                }
                texts_out.append(dict(existing_texts[reference_id]))
                texts_added += 1
            task_id = canonical_sha256(
                ["task", "A", language, entry["locator"], reference_id]
            )
            if task_id in existing_tasks:
                continue
            existing_tasks[task_id] = {
                "task_id": task_id,
                "track": "A",
                "task": "grounded_qa",
                "language": language,
                "domain": domains.get(entry["task_id"], "wikipedia"),
                "topic_id": str(entry["task_id"]).split("<::>")[0],
                "group_id": str(group["group_id"]),
                "split": str(group["split"]),
                "instruction": entry["instruction"],
                "evidence_ids": evidence_ids,
                "reference_id": reference_id,
                "target_bin": _label,
                "provenance": "editorial",
                "reserved": False,
            }
            tasks_out.append(dict(existing_tasks[task_id]))
            tasks_added += 1

    texts_tmp = texts_path.with_suffix(".jsonl.tmp")
    texts_tmp.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in texts_out),
        encoding="utf-8",
    )
    texts_tmp.replace(texts_path)
    tasks_tmp = tasks_path.with_suffix(".jsonl.tmp")
    tasks_tmp.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in tasks_out),
        encoding="utf-8",
    )
    tasks_tmp.replace(tasks_path)
    return {
        "rows": len(register_rows),
        "selected": selected,
        "overflow": overflow,
        "failed": failed,
        "skipped": skipped,
        "texts_added": texts_added,
        "tasks_added": tasks_added,
    }
