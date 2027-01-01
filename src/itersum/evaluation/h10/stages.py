"""H10-D6a milestone 2: run stages (sources first, others follow).

Каждый этап читает входные таблицы D4a, проверяет схемы, права и дубли,
пишет выходные таблицы и ``exclusions``, а события — в ``events.jsonl``
(старт, записи исключений, выход со счётчиками). Этап идемпотентен: при
``--resume`` корректные записи пропускаются, остальные пересчитываются.
Живые провайдеры здесь не вызываются; сетевых обращений нет.
"""

from __future__ import annotations

import json
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from itersum.evaluation.h10.canonical import canonical_sha256, sha256_hex
from itersum.evaluation.h10.errors import IntegrityError, InvalidInputError
from itersum.evaluation.h10.logs import EventLog

REGISTER_REQUIRED = (
    "locator",
    "dataset",
    "revision",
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
REGISTER_FIELDS = REGISTER_REQUIRED + REGISTER_OPTIONAL

SOURCES_FIELDS = (
    "source_id",
    "dataset",
    "revision",
    "locator",
    "retrieved_utc",
    "language",
    "license",
    "attribution",
    "use_ok",
    "send_ok",
    "redistribute_ok",
    "reviewer",
    "review_ref",
    "raw_sha256",
    "clean_sha256",
    "page_id",
    "qid",
    "parent_ids",
    "domain",
    "topic_id",
)
SOURCES_OPTIONAL = ("page_id", "qid", "parent_ids", "domain", "topic_id")


def _read_rows(
    path: Path, required: Sequence[str], optional: Sequence[str]
) -> list[dict[str, Any]]:
    """Прочитать JSONL и проверить поля; ошибки — InvalidInputError."""
    if not path.exists():
        raise InvalidInputError(f"missing table {path}")
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise InvalidInputError(f"cannot read table {path}: {exc}") from exc
    allowed = set(required) | set(optional)
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise InvalidInputError(f"{path}:{number}: invalid JSON ({exc})") from exc
        if not isinstance(row, dict):
            raise InvalidInputError(f"{path}:{number}: row is not a JSON object")
        unknown = sorted(set(row) - allowed)
        if unknown:
            raise InvalidInputError(f"{path}:{number}: unknown fields {unknown}")
        missing = [field for field in required if field not in row]
        if missing:
            raise InvalidInputError(f"{path}:{number}: missing fields {missing}")
        rows.append(row)
    return rows


def _write_rows(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Атомарно записать JSONL: временный файл + переименование."""
    text = "".join(
        json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n" for row in rows
    )
    tmp = path.with_suffix(".jsonl.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _normalize(raw: bytes) -> str:
    """Нормализация D4a: CRLF/CR → LF, NFC, только внешние пробелы."""
    text = raw.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
    return unicodedata.normalize("NFC", text).strip()


def _check_register_row(row: Mapping[str, Any], number: int, path: Path) -> None:
    for field in ("dataset", "revision", "locator", "language", "license", "attribution",
                  "reviewer", "review_ref", "retrieved_utc"):
        value = row[field]
        if not isinstance(value, str) or not value.strip():
            raise InvalidInputError(f"{path}:{number}: empty {field}")
    for field in ("use_ok", "send_ok", "redistribute_ok"):
        if not isinstance(row[field], bool):
            raise InvalidInputError(f"{path}:{number}: {field} must be a boolean")
    try:
        datetime.fromisoformat(str(row["retrieved_utc"]).replace("Z", "+00:00"))
    except ValueError as exc:
        raise InvalidInputError(f"{path}:{number}: invalid retrieved_utc") from exc
    language = row["language"]
    if language not in ("ru", "en"):
        raise InvalidInputError(f"{path}:{number}: language must be ru or en")


def _exclusion_id(stage: str, item_id: str, reason: str, detail: str) -> str:
    return canonical_sha256(["exclusion", stage, item_id, reason, detail])


def run_sources(
    register: Path,
    run_root: Path,
    *,
    run_id: str,
    clock: Callable[[], float] | None = None,
) -> dict[str, int]:
    """Этап sources: реестр D4a → ``sources.jsonl`` + ``exclusions.jsonl``.

    Строки с ``use_ok=false`` исключаются; технические проблемы (нет файла,
    нечитаемые байты) помечаются failed; остальные — ok. Дубли локаторов и
    ключи с разным содержимым останавливают этап.
    """
    events = EventLog(run_root, run_id=run_id, stage="sources", clock=clock)
    events.event("start")
    rows = _read_rows(register, REGISTER_REQUIRED, REGISTER_OPTIONAL)
    seen: dict[str, str] = {}
    sources: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    counts = {"rows_in": len(rows), "rows_ok": 0, "rows_excluded": 0,
              "rows_failed": 0, "rows_pending": 0}
    for number, row in enumerate(rows, 1):
        _check_register_row(row, number, register)
        locator = str(row["locator"])
        signature = f"{row['dataset']}\x00{row['revision']}\x00{locator}"
        if locator in seen:
            if seen[locator] != signature:
                raise IntegrityError(
                    f"{register}:{number}: duplicate locator {locator!r} with different contents"
                )
            raise InvalidInputError(f"{register}:{number}: duplicate locator {locator!r}")
        seen[locator] = signature
        if row["use_ok"] is False:
            counts["rows_excluded"] += 1
            exclusions.append(
                {
                    "event_id": _exclusion_id("sources", locator, "use not permitted", ""),
                    "stage": "sources",
                    "item_id": locator,
                    "reason": "use not permitted",
                    "detail": "",
                }
            )
            events.event("excluded", item_id=locator, reason="use not permitted")
            continue
        path = Path(locator)
        if not path.is_file():
            counts["rows_failed"] += 1
            exclusions.append(
                {
                    "event_id": _exclusion_id("sources", locator, "locator not found", ""),
                    "stage": "sources",
                    "item_id": locator,
                    "reason": "locator not found",
                    "detail": "",
                }
            )
            events.event("failed", item_id=locator, reason="locator not found")
            continue
        try:
            raw = path.read_bytes()
        except OSError as exc:
            counts["rows_failed"] += 1
            exclusions.append(
                {
                    "event_id": _exclusion_id("sources", locator, "unreadable locator", str(exc)),
                    "stage": "sources",
                    "item_id": locator,
                    "reason": "unreadable locator",
                    "detail": str(exc),
                }
            )
            events.event("failed", item_id=locator, reason="unreadable locator")
            continue
        try:
            clean = _normalize(raw)
        except UnicodeDecodeError:
            counts["rows_failed"] += 1
            exclusions.append(
                {
                    "event_id": _exclusion_id("sources", locator, "undecodable UTF-8", ""),
                    "stage": "sources",
                    "item_id": locator,
                    "reason": "undecodable UTF-8",
                    "detail": "",
                }
            )
            events.event("failed", item_id=locator, reason="undecodable UTF-8")
            continue
        if not clean:
            counts["rows_failed"] += 1
            exclusions.append(
                {
                    "event_id": _exclusion_id("sources", locator, "empty after cleaning", ""),
                    "stage": "sources",
                    "item_id": locator,
                    "reason": "empty after cleaning",
                    "detail": "",
                }
            )
            events.event("failed", item_id=locator, reason="empty after cleaning")
            continue
        counts["rows_ok"] += 1
        source_id = canonical_sha256(
            ["source", row["dataset"], row["revision"], locator]
        )
        out: dict[str, Any] = {
            "source_id": source_id,
            "dataset": row["dataset"],
            "revision": row["revision"],
            "locator": locator,
            "retrieved_utc": row["retrieved_utc"],
            "language": row["language"],
            "license": row["license"],
            "attribution": row["attribution"],
            "use_ok": True,
            "send_ok": row["send_ok"],
            "redistribute_ok": row["redistribute_ok"],
            "reviewer": row["reviewer"],
            "review_ref": row["review_ref"],
            "raw_sha256": sha256_hex(raw),
            "clean_sha256": sha256_hex(clean.encode("utf-8")),
        }
        for field in SOURCES_OPTIONAL:
            if row.get(field) is not None:
                out[field] = row[field]
        sources.append(out)
    if sources:
        _write_rows(run_root / "sources.jsonl", sources)
    if exclusions:
        _write_rows(run_root / "exclusions.jsonl", exclusions)
    events.event("exit", **counts)
    return counts
