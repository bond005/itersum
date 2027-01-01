"""H10-D6a milestone 2: run stages (sources first, others follow).

Каждый этап читает входные таблицы D4a, проверяет схемы, права и дубли,
пишет выходные таблицы и ``exclusions``, а события — в ``events.jsonl``
(старт, записи исключений, выход со счётчиками). Этап идемпотентен: при
``--resume`` корректные записи пропускаются, остальные пересчитываются.
Живые провайдеры здесь не вызываются; сетевых обращений нет.
"""

from __future__ import annotations

import json
import re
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

SOURCES_REQUIRED = (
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
)
SOURCES_OPTIONAL = ("page_id", "qid", "parent_ids", "domain", "topic_id")
SOURCES_FIELDS = SOURCES_REQUIRED + SOURCES_OPTIONAL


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


SPLIT_FIELDS = ("group_id", "split", "reserved", "source_ids")
TEXT_FIELDS = ("text_id", "source_ids", "language", "role", "text", "sha256", "sections", "lengths")
JACCARD_THRESHOLD = 0.85
MIN_MERGE_WORDS = 50


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


def _fivegrams(words: Sequence[str]) -> set[tuple[str, ...]]:
    return {tuple(words[i : i + 5]) for i in range(len(words) - 4)}


def _jaccard(left: set[tuple[str, ...]], right: set[tuple[str, ...]]) -> float:
    if not left and not right:
        return 0.0
    return len(left & right) / len(left | right)


def assign_split(group_id: str, reserved: bool) -> str:
    """Назначение D4a: 0–49 development, 50–69 validation, 70–99 test; резерв — test."""
    if reserved:
        return "test"
    value = int(sha256_hex(("42:" + group_id).encode("utf-8")), 16) % 100
    if value < 50:
        return "development"
    if value < 70:
        return "validation"
    return "test"


def fill_quotas(
    shortfalls: Mapping[str, int], pool: Sequence[str]
) -> dict[str, list[str]]:
    """Заполнить недобор квот из пула в порядке хешей (возрастание group_id)."""
    picked: dict[str, list[str]] = {}
    used: set[str] = set()
    for split_name, need in shortfalls.items():
        chosen = [group_id for group_id in sorted(pool) if group_id not in used][:need]
        used.update(chosen)
        picked[split_name] = chosen
    return picked


class _UnionFind:
    def __init__(self, nodes: Sequence[str]) -> None:
        self._parent = {node: node for node in nodes}

    def find(self, node: str) -> str:
        root = node
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[node] != root:
            self._parent[node], node = root, self._parent[node]
        return root

    def union(self, left: str, right: str) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            self._parent[right_root] = left_root


def run_split(
    sources: Path,
    run_root: Path,
    *,
    run_id: str,
    phase: str = "main",
    texts: Path | None = None,
    reserved_topics: frozenset[str] = frozenset(),
    clock: Callable[[], float] | None = None,
) -> dict[str, int]:
    """Этап split: компоненты связности источников → ``split.jsonl``.

    Рёбра: общий QID, общий ``topic_id``, равный ``clean_sha256``, связи
    ``parent_ids``; для источников от 50 слов — пятиграммы слов с Jaccard
    ≥ 0.85. Эталоны объединяют свои ``source_ids``; повторы секций и
    неизвестные внешние ключи — нарушение целостности. В фазе ``pilot`` все
    группы остаются в ``pilot``; в ``main`` — назначение по хешу ``42:``,
    резервные темы в ``test``. Выход неизменяем: расхождение с существующим
    файлом — IntegrityError.
    """
    if phase not in ("main", "pilot"):
        raise InvalidInputError(f"unknown phase {phase!r}")
    events = EventLog(run_root, run_id=run_id, stage="split", clock=clock)
    events.event("start")
    source_rows = _read_rows(sources, SOURCES_REQUIRED, SOURCES_OPTIONAL)
    ids = [str(row["source_id"]) for row in source_rows]
    if len(set(ids)) != len(ids):
        raise InvalidInputError(f"duplicate source_id in {sources}")
    uf = _UnionFind(ids)
    by_qid: dict[str, list[str]] = {}
    by_topic: dict[str, list[str]] = {}
    by_hash: dict[str, list[str]] = {}
    topics_by_source: dict[str, set[str]] = {}
    grams_by_source: dict[str, set[tuple[str, ...]]] = {}
    known = set(ids)
    for row in source_rows:
        sid = str(row["source_id"])
        qid = row.get("qid")
        if isinstance(qid, str) and qid:
            by_qid.setdefault(qid, []).append(sid)
        topic = row.get("topic_id")
        if isinstance(topic, str) and topic:
            by_topic.setdefault(topic, []).append(sid)
            topics_by_source.setdefault(sid, set()).add(topic)
        clean_hash = row.get("clean_sha256")
        if isinstance(clean_hash, str) and clean_hash:
            by_hash.setdefault(clean_hash, []).append(sid)
        parents = row.get("parent_ids")
        if parents is not None:
            if not isinstance(parents, list) or not all(
                isinstance(p, str) for p in parents
            ):
                raise InvalidInputError(
                    f"{sources}: source {sid}: parent_ids must be a list of strings"
                )
            for parent in parents:
                if parent not in known:
                    raise InvalidInputError(f"{sources}: source {sid}: unknown parent {parent!r}")
                uf.union(sid, parent)
        try:
            words = _words(_normalize(Path(str(row["locator"])).read_bytes()))
        except (OSError, UnicodeDecodeError) as exc:
            raise InvalidInputError(f"{sources}: cannot read locator for {sid}: {exc}") from exc
        if len(words) >= MIN_MERGE_WORDS:
            grams_by_source[sid] = _fivegrams(words)
    for group in by_qid.values():
        for other in group[1:]:
            uf.union(group[0], other)
    for group in by_topic.values():
        for other in group[1:]:
            uf.union(group[0], other)
    for group in by_hash.values():
        for other in group[1:]:
            uf.union(group[0], other)
    gram_ids = sorted(grams_by_source)
    for index, left_id in enumerate(gram_ids):
        for right_id in gram_ids[index + 1 :]:
            if _jaccard(grams_by_source[left_id], grams_by_source[right_id]) >= JACCARD_THRESHOLD:
                uf.union(left_id, right_id)
    if texts is not None:
        for number, row in enumerate(_read_rows(texts, TEXT_FIELDS, ()), 1):
            if row["role"] != "reference":
                continue
            source_ids = row["source_ids"]
            if not isinstance(source_ids, list) or not all(
                isinstance(s, str) for s in source_ids
            ):
                raise InvalidInputError(f"{texts}:{number}: source_ids must be a list of strings")
            for source in source_ids:
                if source not in known:
                    raise IntegrityError(
                        f"{texts}:{number}: reference {row['text_id']!r} "
                        f"references unknown source {source!r}"
                    )
            for other in source_ids[1:]:
                uf.union(source_ids[0], other)
            sections = row.get("sections")
            if sections is not None:
                if not isinstance(sections, list):
                    raise InvalidInputError(f"{texts}:{number}: sections must be a list")
                section_ids = [
                    section.get("id") for section in sections if isinstance(section, dict)
                ]
                if len(section_ids) != len(set(section_ids)):
                    raise IntegrityError(
                        f"{texts}:{number}: repeated section ID in {row['text_id']!r}"
                    )
        refs_by_hash: dict[str, list[list[str]]] = {}
        for row in _read_rows(texts, TEXT_FIELDS, ()):
            if row["role"] != "reference":
                continue
            refs_by_hash.setdefault(str(row["sha256"]), []).append(
                [str(s) for s in row["source_ids"]]
            )
        for refs in refs_by_hash.values():
            if len(refs) > 1:
                for ref in refs[1:]:
                    for source in ref:
                        uf.union(refs[0][0], source)
    components: dict[str, list[str]] = {}
    for sid in ids:
        components.setdefault(uf.find(sid), []).append(sid)
    output: list[dict[str, Any]] = []
    counts: dict[str, int] = {
        "groups": len(components),
        "development": 0,
        "validation": 0,
        "test": 0,
        "pilot": 0,
        "reserved": 0,
    }
    for members in components.values():
        members_sorted = sorted(members)
        group_id = canonical_sha256(members_sorted)
        topics: set[str] = set()
        for sid in members_sorted:
            topics.update(topics_by_source.get(sid, ()))
        reserved_in = topics & set(reserved_topics)
        if reserved_in and topics - set(reserved_topics):
            raise IntegrityError(
                f"group {group_id} mixes reserved topics {sorted(reserved_in)} "
                f"with free topics {sorted(topics - set(reserved_topics))}"
            )
        reserved = bool(reserved_in)
        split = "pilot" if phase == "pilot" else assign_split(group_id, reserved)
        output.append(
            {
                "group_id": group_id,
                "split": split,
                "reserved": reserved,
                "source_ids": members_sorted,
            }
        )
        counts[split] += 1
        if reserved:
            counts["reserved"] += 1
    output.sort(key=lambda row: str(row["group_id"]))
    path = run_root / "split.jsonl"
    if path.exists():
        existing = _read_rows(path, SPLIT_FIELDS, ())
        expected = [dict(row) for row in output]
        if [dict(row) for row in existing] != expected:
            raise IntegrityError(
                f"split map {path} differs from the recomputed map; "
                "the split is immutable once frozen (H10-D4a)"
            )
    else:
        _write_rows(path, output)
    events.event("exit", **counts)
    return counts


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
