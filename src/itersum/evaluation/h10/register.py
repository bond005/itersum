"""H10-D6a milestone 4: D4a register candidate builders.

Сборщики строят строки-кандидаты ``register.jsonl`` (вне отслеживаемых файлов)
из закрытого списка источников H10-corpus: IBM MTRAG (A, EN), выгрузки
Википедии RU/EN (B/C) и заказанные экспертные задания. Права по умолчанию —
запрещены (``use_ok/send_ok/redistribute_ok = false``) до проверки
руководителя: код никогда сам не переключает права. Каждая выпущенная строка
обязана проходить проверку этапа ``sources``; решения о включении остаются за
руководителем и рецензентами.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from itersum.evaluation.h10.errors import InvalidInputError

REGISTER_FIELDS = (
    "dataset",
    "revision",
    "locator",
    "language",
    "license",
    "attribution",
    "use_ok",
    "send_ok",
    "redistribute_ok",
    "reviewer",
    "review_ref",
    "retrieved_utc",
)
REGISTER_OPTIONAL = ("page_id", "qid", "parent_ids", "domain", "topic_id")
MTRAG_ANSWERABLE = ["ANSWERABLE"]


def register_row(
    *,
    dataset: str,
    revision: str,
    locator: str,
    language: str,
    license: str,
    attribution: str,
    reviewer: str,
    review_ref: str,
    retrieved_utc: str,
    **optional: Any,
) -> dict[str, Any]:
    """Строка реестра D4a; права по умолчанию запрещены, поля проверяются."""
    for field in ("dataset", "revision", "locator", "language", "license", "attribution",
                  "reviewer", "review_ref", "retrieved_utc"):
        if field not in locals() or not locals()[field]:
            raise InvalidInputError(f"register row: missing {field}")
    row: dict[str, Any] = {
        "dataset": dataset,
        "revision": revision,
        "locator": locator,
        "language": language,
        "license": license,
        "attribution": attribution,
        "use_ok": False,
        "send_ok": False,
        "redistribute_ok": False,
        "reviewer": reviewer,
        "review_ref": review_ref,
        "retrieved_utc": retrieved_utc,
    }
    for key, value in optional.items():
        if value is not None:
            row[key] = value
    return row


def write_register(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Записать реестр каноническим JSONL (одна запись на строку, LF)."""
    path.write_text(
        "".join(
            json.dumps(dict(row), ensure_ascii=False, separators=(",", ":")) + "\n"
            for row in rows
        ),
        encoding="utf-8",
    )


def extract_mtrag(
    source: Path,
    out_dir: Path,
    *,
    revision: str,
    reviewer: str,
    review_ref: str,
    retrieved_utc: str,
    license: str = "Apache-2.0",
    attribution: str = "IBM MTRAG (mt-rag-benchmark)",
    exclude_h9: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Строки-кандидаты A из IBM MTRAG ``reference.jsonl`` (H10-corpus D4a).

    Допускаются только ``Answerability=["ANSWERABLE"]``, ровно один эталон и
    непустые свидетельства; ``instruction`` — текст последней реплики диалога.
    Целиком исключаются диалоги из H9 ``mtrag_tasks.csv`` (``doc_id`` до
    ``<::>``). Для каждой задачи в ``out_dir`` пишется файл-выгрузка (она же
    ``locator``); строки несут права «по умолчанию запрещено».
    """
    try:
        lines = source.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise InvalidInputError(f"cannot read MTRAG source {source}: {exc}") from exc
    h9_tasks: set[str] = set()
    if exclude_h9 is not None:
        try:
            csv_lines = exclude_h9.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            raise InvalidInputError(f"cannot read H9 exclusions {exclude_h9}: {exc}") from exc
        if csv_lines:
            header = csv_lines[0].split(",")
            try:
                column = header.index("doc_id")
            except ValueError as exc:
                raise InvalidInputError(
                    f"H9 exclusions {exclude_h9}: missing doc_id column"
                ) from exc
            for csv_line in csv_lines[1:]:
                cells = csv_line.split(",")
                if column < len(cells):
                    h9_tasks.add(cells[column].split("<::>")[0])
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    skipped: dict[str, int] = {}
    seen: set[str] = set()
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except ValueError as exc:
            raise InvalidInputError(f"{source}:{number}: invalid JSON ({exc})") from exc
        if not isinstance(raw, dict):
            raise InvalidInputError(f"{source}:{number}: row is not a JSON object")
        task_id = str(raw.get("task_id", ""))
        if not task_id or task_id in seen:
            skipped["duplicate_id"] = skipped.get("duplicate_id", 0) + 1
            continue
        seen.add(task_id)
        if task_id.split("<::>")[0] in h9_tasks:
            skipped["h9_excluded"] = skipped.get("h9_excluded", 0) + 1
            continue
        answerability = raw.get("answerability", raw.get("Answerability"))
        targets = raw.get("targets")
        contexts = raw.get("contexts")
        dialogue = raw.get("input")
        if answerability != MTRAG_ANSWERABLE:
            skipped["not_answerable"] = skipped.get("not_answerable", 0) + 1
            continue
        if not isinstance(targets, list) or len(targets) != 1 or not isinstance(targets[0], dict):
            skipped["not_single_target"] = skipped.get("not_single_target", 0) + 1
            continue
        if not isinstance(contexts, list) or not contexts or not all(
            isinstance(item, dict) and str(item.get("text", "")).strip() for item in contexts
        ):
            skipped["no_evidence"] = skipped.get("no_evidence", 0) + 1
            continue
        if not isinstance(dialogue, list) or not dialogue:
            skipped["no_dialogue"] = skipped.get("no_dialogue", 0) + 1
            continue
        last_turn = dialogue[-1]
        if not isinstance(last_turn, dict) or not str(last_turn.get("text", "")).strip():
            skipped["no_question"] = skipped.get("no_question", 0) + 1
            continue
        extraction: dict[str, Any] = {
            "task_id": task_id,
            "instruction": str(last_turn["text"]),
            "history": [
                {"speaker": str(turn.get("speaker", "")), "text": str(turn.get("text", ""))}
                for turn in dialogue
                if isinstance(turn, dict)
            ],
            "contexts": [
                {"document_id": str(item.get("document_id", "")), "text": str(item.get("text", ""))}
                for item in contexts
            ],
            "target": str(targets[0].get("text", "")),
        }
        extraction_path = out_dir / f"mtrag-{task_id}.json"
        extraction_path.write_text(
            json.dumps(extraction, ensure_ascii=False, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        rows.append(
            register_row(
                dataset="mtrag",
                revision=revision,
                locator=str(extraction_path),
                language="en",
                license=license,
                attribution=attribution,
                reviewer=reviewer,
                review_ref=review_ref,
                retrieved_utc=retrieved_utc,
            )
        )
    return rows, skipped
