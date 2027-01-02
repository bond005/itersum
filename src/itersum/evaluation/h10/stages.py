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
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from itersum.evaluation.h10.canonical import canonical_sha256, sha256_hex
from itersum.evaluation.h10.errors import BudgetError, IntegrityError, InvalidInputError
from itersum.evaluation.h10.logs import EventLog
from itersum.evaluation.h10.providers import (
    CallFingerprint,
    ProviderResult,
    TransientFailure,
    check_send,
    reservation_cost,
    with_retries,
)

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


def _dedup_last(
    rows: Sequence[Mapping[str, Any]], key: str
) -> list[dict[str, Any]]:
    """Последняя запись с одинаковым ключом побеждает; порядок — по ключу.

    Повторный запуск этапа дописывает новые строки для переделанных задач;
    таблицы адресуются по ID, поэтому при записи дубликаты исключаются, а
    свежий статус заменяет прежний.
    """
    merged: dict[str, dict[str, Any]] = {}
    for row in rows:
        merged[str(row[key])] = dict(row)
    return [merged[k] for k in sorted(merged)]


def _flush_pairs_texts(
    pairs_path: Path,
    pairs_out: Sequence[Mapping[str, Any]],
    run_texts_path: Path,
    text_rows: Sequence[Mapping[str, Any]],
    new_texts: Mapping[str, Mapping[str, Any]],
) -> None:
    """Инкрементальная запись пар и текстов после каждого завершённого объекта.

    Оплаченные вызовы не должны теряться при обрыве этапа: повторный запуск
    пропускает уже записанные ``ok``-строки (иденпотентность ``--resume``).
    """
    _write_rows(
        pairs_path,
        sorted(
            _dedup_last(pairs_out, "pair_id"),
            key=lambda row: str(row["pair_id"]),
        ),
    )
    merged: dict[str, Mapping[str, Any]] = {
        str(row["text_id"]): row for row in text_rows
    }
    merged.update(new_texts)
    _write_rows(
        run_texts_path,
        [dict(merged[key]) for key in sorted(merged)],
    )


def _flush_translate(
    pairs_path: Path,
    pairs_out: Sequence[Mapping[str, Any]],
    reviews_path: Path,
    reviews_out: Sequence[Mapping[str, Any]],
    run_texts_path: Path,
    text_rows: Sequence[Mapping[str, Any]],
    new_texts: Mapping[str, Mapping[str, Any]],
) -> None:
    """Инкрементальная запись пар, отзывов и текстов после каждой задачи."""
    _flush_pairs_texts(pairs_path, pairs_out, run_texts_path, text_rows, new_texts)
    _write_rows(
        reviews_path,
        sorted(
            _dedup_last(reviews_out, "review_id"),
            key=lambda row: str(row["review_id"]),
        ),
    )


def _normalize(raw: bytes) -> str:
    """Нормализация D4a: CRLF/CR → LF, NFC, только внешние пробелы."""
    text = raw.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
    return unicodedata.normalize("NFC", text).strip()


TASK_FIELDS = (
    "task_id",
    "track",
    "task",
    "language",
    "domain",
    "topic_id",
    "group_id",
    "split",
    "instruction",
    "evidence_ids",
    "reference_id",
    "target_bin",
    "provenance",
    "reserved",
)
PAIR_FIELDS = (
    "pair_id",
    "task_id",
    "candidate_id",
    "origin",
    "variant",
    "bin_ref",
    "bin_cand",
    "status",
)
PAIR_OPTIONAL = ("reason",)
LINEAGE_FIELDS = ("item_id", "parent_ids", "operation", "flags")
LOCAL_PROVIDERS = frozenset(
    {"local", "fake", "cascade", "cascade_vllm", "llama_server"}
)


def _generator_user(
    task: Mapping[str, Any], evidence: Sequence[Mapping[str, Any]]
) -> str:
    """Канонический пользовательский JSON генератора с порядковыми номерами
    вместо ID документов; эталон и чужие ответы не попадают в запрос."""
    payload = {
        "instruction": task["instruction"],
        "evidence": [
            {"id": str(index), "text": row["text"]}
            for index, row in enumerate(evidence, 1)
        ],
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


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


def _cell_pair_id(task_id: str, origin: str, candidate_id: str | None) -> str:
    return canonical_sha256(["pair", task_id, origin, candidate_id])


def run_generate(
    tasks: Path,
    texts: Path,
    run_root: Path,
    *,
    run_id: str,
    providers: Mapping[str, Any],
    prompts: Mapping[str, Any],
    output_budgets: Mapping[str, int],
    budget: Any,
    sources: Path | None = None,
    flag_fn: Callable[[str], Sequence[str]] | None = None,
    sleep: Callable[[float], None] | None = None,
    clock: Callable[[], float] | None = None,
) -> dict[str, int]:
    """Этап generate: задания A × генераторы → тексты кандидатов и пары.

    Промпт — системное сообщение языка задания и канонический JSON
    ``{instruction, evidence:[{id,text}]}`` с порядковыми номерами; эталон и
    чужие ответы не попадают в запрос. Веха 4: подсчёт до отправки и ключи
    ``texts.lengths`` берутся у самого провайдера (``count_chat``/``count_text``/
    ``lengths_key``): живые адаптеры рендерят по чат-шаблону, фейки считают
    символы. Перед каждым вызовом проверяется контекст (ячейка недоступна —
    до вызова); испорченный или усечённый вывод повторяется один раз с
    удвоенным резервом. Отказы и ответы не на том языке сохраняются с флагами
    в ``lineage.jsonl``. Внешним провайдерам запрещены источники без ``send_ok``.
    """
    from itersum.evaluation.h10.logs import AttemptLog

    if not providers:
        raise InvalidInputError("no generator providers")
    system_prompts = prompts.get("generator")
    if not isinstance(system_prompts, dict):
        raise InvalidInputError("prompts: missing generator section")
    events = EventLog(run_root, run_id=run_id, stage="generate", clock=clock)
    events.event("start")
    attempts_log = AttemptLog(run_root, run_id=run_id, clock=clock)
    task_rows = _read_rows(tasks, TASK_FIELDS, ())
    if len({str(row["task_id"]) for row in task_rows}) != len(task_rows):
        raise InvalidInputError(f"duplicate task_id in {tasks}")
    text_rows = _read_rows(texts, TEXT_FIELDS, ())
    by_text_id: dict[str, dict[str, Any]] = {}
    for row in text_rows:
        key = str(row["text_id"])
        if key in by_text_id:
            raise IntegrityError(f"duplicate text_id {key!r} in {texts}")
        by_text_id[key] = row
    sources_map: dict[str, dict[str, Any]] = {}
    if sources is not None:
        for row in _read_rows(sources, SOURCES_REQUIRED, SOURCES_OPTIONAL):
            sources_map[str(row["source_id"])] = row
    pairs_path = run_root / "pairs.jsonl"
    existing_pairs: dict[str, dict[str, Any]] = {}
    if pairs_path.exists():
        for row in _read_rows(pairs_path, PAIR_FIELDS, PAIR_OPTIONAL):
            existing_pairs[str(row["pair_id"])] = row
    existing_texts: dict[str, dict[str, Any]] = {}
    run_texts_path = run_root / "texts.jsonl"
    if run_texts_path.exists():
        for row in _read_rows(run_texts_path, TEXT_FIELDS, ()):
            existing_texts[str(row["text_id"])] = row
    flagger = flag_fn if flag_fn is not None else (lambda _text: ())
    sleeper = sleep if sleep is not None else (lambda _delay: None)
    counts = {
        "rows_in": len(task_rows) * len(providers),
        "rows_ok": 0,
        "rows_excluded": 0,
        "rows_failed": 0,
        "rows_pending": 0,
    }
    pairs_out = list(existing_pairs.values())
    pairs_out = [dict(row) for row in pairs_out]
    lineage_rows: list[dict[str, Any]] = []
    for task in task_rows:
        for family, provider in sorted(providers.items()):
            if task["track"] != "A":
                counts["rows_excluded"] += 1
                continue
            if task["language"] not in ("en", "ru"):
                raise InvalidInputError(f"task {task['task_id']!r}: language must be en or ru")
            key = f"{task['task_id']}:{family}"
            spec = getattr(provider, "spec", None)
            if spec is None:
                raise InvalidInputError(f"provider {family!r} has no spec")
            max_output = output_budgets.get(str(task["target_bin"]))
            if not isinstance(max_output, int) or max_output <= 0:
                raise InvalidInputError(
                    f"missing output budget for bin {task['target_bin']!r}"
                )
            if any(
                row["status"] == "ok" and row["task_id"] == task["task_id"]
                and row["origin"] == family
                for row in pairs_out
            ):
                counts["rows_ok"] += 1
                continue
            pairs_out = [
                row
                for row in pairs_out
                if not (
                    row["task_id"] == task["task_id"]
                    and row["origin"] == family
                    and row["variant"] == "core"
                )
            ]
            system = system_prompts.get(str(task["language"]))
            if not isinstance(system, str):
                raise InvalidInputError(
                    f"missing generator prompt for language {task['language']!r}"
                )
            evidence: list[dict[str, Any]] = []
            missing: list[str] = []
            for evidence_id in task["evidence_ids"]:
                evidence_row = by_text_id.get(str(evidence_id))
                if evidence_row is None or evidence_row["role"] != "source":
                    missing.append(str(evidence_id))
                else:
                    evidence.append(evidence_row)
            if missing:
                counts["rows_pending"] += 1
                pairs_out.append(
                    {
                        "pair_id": _cell_pair_id(str(task["task_id"]), family, None),
                        "task_id": task["task_id"],
                        "candidate_id": None,
                        "origin": family,
                        "variant": "core",
                        "bin_ref": task["target_bin"],
                        "bin_cand": task["target_bin"],
                        "status": "pending",
                        "reason": f"evidence documents missing: {sorted(missing)}",
                    }
                )
                events.event("pending", item_id=key, reason="missing evidence")
                continue
            if spec.provider not in LOCAL_PROVIDERS:
                denied = []
                for evidence_row in evidence:
                    for source in evidence_row["source_ids"]:
                        source_row = sources_map.get(str(source))
                        if source_row is None or source_row.get("send_ok") is not True:
                            denied.append(str(source))
                if denied:
                    counts["rows_failed"] += 1
                    pairs_out.append(
                        {
                            "pair_id": _cell_pair_id(str(task["task_id"]), family, None),
                            "task_id": task["task_id"],
                            "candidate_id": None,
                            "origin": family,
                            "variant": "core",
                            "bin_ref": task["target_bin"],
                            "bin_cand": task["target_bin"],
                            "status": "failed",
                            "reason": (
                                "evidence not cleared for transmission: "
                                + ", ".join(sorted(set(denied)))
                            ),
                        }
                    )
                    events.event("failed", item_id=key, reason="rights denied")
                    continue
            user = _generator_user(task, evidence)
            input_tokens = provider.count_chat(system, user)
            try:
                check_send(int(spec.context_cap), input_tokens, max_output)
            except Exception as exc:
                from itersum.evaluation.h10.errors import BudgetError

                if not isinstance(exc, BudgetError):
                    raise
                counts["rows_failed"] += 1
                pairs_out.append(
                    {
                        "pair_id": _cell_pair_id(str(task["task_id"]), family, None),
                        "task_id": task["task_id"],
                        "candidate_id": None,
                        "origin": family,
                        "variant": "core",
                        "bin_ref": task["target_bin"],
                        "bin_cand": task["target_bin"],
                        "status": "failed",
                        "reason": (
                            f"cell unavailable: input {input_tokens} + reserve "
                            f"{max_output} exceed context {spec.context_cap}"
                        ),
                    }
                )
                events.event("failed", item_id=key, reason="cell unavailable")
                continue

            def call(
                attempt: int,
                _spec: Any = spec,
                _max_output: int = max_output,
                _system: str = system,
                _user: str = user,
                _input_tokens: int = input_tokens,
                _key: str = key,
                _provider: Any = provider,
            ) -> ProviderResult:
                max_for_attempt = _max_output * (2 if attempt else 1)
                fingerprint = CallFingerprint(
                    role="generator",
                    model=str(_spec.name),
                    revision=_spec.revision,
                    parameters=(
                        ("temperature", 0.65),
                        ("top_p", 0.95),
                        ("seed", 42),
                        ("reasoning", "off"),
                    ),
                    view=None,
                    order=None,
                    limits=(_input_tokens, max_for_attempt),
                    input_sha256=canonical_sha256({"system": _system, "user": _user}),
                )
                request_id = canonical_sha256(
                    ["request", run_id, _key, attempt, fingerprint.digest()]
                )
                try:
                    result = _provider(attempt, fingerprint, system=_system, user=_user)
                except TransientFailure as exc:
                    attempts_log.attempt(
                        request_id=request_id,
                        key=_key,
                        attempt=attempt,
                        finish_reason=exc.kind,
                        input_tokens=_input_tokens,
                        output_tokens=0,
                        cost=0.0,
                        ok=False,
                    )
                    raise
                usage = result.usage
                cost = (
                    reservation_cost(
                        float(_spec.price_per_million),
                        usage.input_tokens,
                        usage.output_tokens,
                    )
                    if usage is not None
                    else reservation_cost(
                        float(_spec.price_per_million), _input_tokens, max_for_attempt
                    )
                )
                attempts_log.attempt(
                    request_id=request_id,
                    key=_key,
                    attempt=attempt,
                    finish_reason=result.finish_reason,
                    input_tokens=_input_tokens,
                    output_tokens=usage.output_tokens if usage is not None else 0,
                    cost=cost,
                    ok=result.ok,
                )
                budget.settle(_input_tokens, max_for_attempt, usage)
                if result.ok and (
                    not isinstance(result.output, str) or not result.output.strip()
                ):
                    return ProviderResult(False, "malformed", None, None)
                if result.ok and result.finish_reason == "length":
                    return ProviderResult(False, "malformed", None, None)
                return ProviderResult(
                    result.ok, result.finish_reason, result.output, result.usage
                )

            def reserve_for(
                attempt: int,
                _max_output: int = max_output,
                _input_tokens: int = input_tokens,
            ) -> None:
                budget.reserve(_input_tokens, _max_output * (2 if attempt else 1))

            result = with_retries(call, sleep=sleeper, reserve=reserve_for)
            if not result.ok:
                counts["rows_failed"] += 1
                pairs_out.append(
                    {
                        "pair_id": _cell_pair_id(str(task["task_id"]), family, None),
                        "task_id": task["task_id"],
                        "candidate_id": None,
                        "origin": family,
                        "variant": "core",
                        "bin_ref": task["target_bin"],
                        "bin_cand": task["target_bin"],
                        "status": "failed",
                        "reason": f"generation failed: {result.finish_reason}",
                    }
                )
                events.event("failed", item_id=key, reason=result.finish_reason)
                continue
            answer = str(result.output)
            text_id = canonical_sha256(
                ["text", "candidate", [], sha256_hex(answer.encode("utf-8"))]
            )
            candidate_row: dict[str, Any] = {
                "text_id": text_id,
                "source_ids": [],
                "language": task["language"],
                "role": "candidate",
                "text": answer,
                "sha256": sha256_hex(answer.encode("utf-8")),
                "sections": [],
                "lengths": {provider.lengths_key: provider.count_text(answer)},
            }
            existing_texts[text_id] = candidate_row
            flags = list(flagger(answer))
            if flags:
                lineage_rows.append(
                    {
                        "item_id": _cell_pair_id(str(task["task_id"]), family, text_id),
                        "parent_ids": [task["task_id"], text_id],
                        "operation": "generate",
                        "flags": flags,
                    }
                )
            pairs_out.append(
                {
                    "pair_id": _cell_pair_id(str(task["task_id"]), family, text_id),
                    "task_id": task["task_id"],
                    "candidate_id": text_id,
                    "origin": family,
                    "variant": "core",
                    "bin_ref": task["target_bin"],
                    "bin_cand": task["target_bin"],
                    "status": "ok",
                }
            )
            counts["rows_ok"] += 1
            events.event("item", item_id=key, status="ok")
            _flush_pairs_texts(
                pairs_path,
                pairs_out,
                run_texts_path,
                text_rows,
                existing_texts,
            )
    pairs_out.sort(key=lambda row: str(row["pair_id"]))
    _write_rows(pairs_path, pairs_out)
    merged_texts: dict[str, dict[str, Any]] = {
        str(row["text_id"]): row for row in text_rows
    }
    merged_texts.update(existing_texts)
    _write_rows(
        run_texts_path,
        [merged_texts[key] for key in sorted(merged_texts)],
    )
    if lineage_rows:
        lineage_path = run_root / "lineage.jsonl"
        prior: list[dict[str, Any]] = []
        if lineage_path.exists():
            prior = _read_rows(lineage_path, LINEAGE_FIELDS, ())
        known_ids = {str(row["item_id"]) for row in prior}
        _write_rows(
            lineage_path,
            [*prior, *[row for row in lineage_rows if row["item_id"] not in known_ids]],
        )
    events.event("exit", **counts)
    return counts


REVIEW_FIELDS = ("review_id", "item_id", "reviewer_id", "kind", "view", "order", "status")
REVIEW_OPTIONAL = (
    "score",
    "coverage",
    "support",
    "choice",
    "evidence",
    "reason",
    "request_id",
)
SPLIT_FIELDS_READ = ("group_id", "split", "reserved", "source_ids")
TRANSLATE_INPUT_CAP = 4096
TRANSLATE_RESERVE = 8192


def _section_items(text_row: Mapping[str, Any]) -> list[dict[str, str]]:
    """Разделы текста как {id,text} по полуоткрытым смещениям; без разделов —
    один элемент с id ``0``."""
    text = str(text_row["text"])
    sections = text_row.get("sections")
    items: list[dict[str, str]] = []
    if isinstance(sections, list):
        for section in sections:
            if not isinstance(section, dict):
                continue
            start = int(section["start"])
            end = int(section["end"])
            items.append({"id": str(section["id"]), "text": text[start:end]})
    if not items:
        items = [{"id": "0", "text": text}]
    return items


def _split_paragraphs(
    item: Mapping[str, str], tokenizer: Callable[[str], int], cap: int
) -> list[dict[str, str]] | None:
    """Разбить негабаритный элемент по границам абзацев; одиночный абзац
    больше лимита — ``None`` (отказ)."""
    if tokenizer(item["text"]) <= cap:
        return [dict(item)]
    parts = [part for part in item["text"].split("\n\n") if part.strip()]
    if not parts:
        parts = [item["text"]]
    if any(tokenizer(part) > cap for part in parts):
        return None
    return [
        {"id": f"{item['id']}#{index + 1}", "text": part}
        for index, part in enumerate(parts)
    ]


def _translation_user(items: Sequence[Mapping[str, str]]) -> str:
    """Пользовательский JSON переводчика — массив ``{id,text}`` сегментов."""
    return json.dumps(
        [{"id": item["id"], "text": item["text"]} for item in items],
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _parse_translation_output(output: str) -> list[dict[str, str]] | None:
    """Разобрать JSON-массив {id,text}; невалидный формат — None."""
    try:
        items = json.loads(output)
    except ValueError:
        return None
    if not isinstance(items, list):
        return None
    parsed: list[dict[str, str]] = []
    for item in items:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("id"), str)
            or not isinstance(item.get("text"), str)
            or not item["id"]
            or not item["text"].strip()
        ):
            return None
        parsed.append({"id": item["id"], "text": item["text"]})
    return parsed


def _translate_chunk(
    *,
    translator: Any,
    spec: Any,
    system: str,
    chunk: Sequence[dict[str, str]],
    key: str,
    run_id: str,
    budget: Any,
    attempts_log: Any,
    sleeper: Callable[[float], None],
) -> tuple[list[dict[str, str]] | None, str]:
    """Перевести один сегмент; повторы D6a, проверка ID и список дефектов.

    Возвращает (распарсенные элементы, причина провала или пустая строка).
    """
    base_user = _translation_user(chunk)
    input_tokens = translator.count_chat(system, base_user)
    expected = {item["id"] for item in chunk}
    defects = ""

    def call(
        attempt: int,
        _translator: Any = translator,
        _spec: Any = spec,
    ) -> ProviderResult:
        nonlocal defects
        if attempt == 0:
            user = base_user
        else:
            user = json.dumps(
                {
                    "items": [{"id": item["id"], "text": item["text"]} for item in chunk],
                    "defects": defects,
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )
        fingerprint = CallFingerprint(
            role="translator",
            model=str(_spec.name),
            revision=_spec.revision,
            parameters=(
                ("temperature", 0),
                ("reasoning", "off"),
            ),
            view=None,
            order=None,
            limits=(input_tokens, TRANSLATE_RESERVE),
            input_sha256=canonical_sha256({"system": system, "user": user}),
        )
        request_id = canonical_sha256(
            ["request", run_id, key, attempt, fingerprint.digest()]
        )
        try:
            result = _translator(attempt, fingerprint, system=system, user=user)
        except TransientFailure as exc:
            attempts_log.attempt(
                request_id=request_id,
                key=key,
                attempt=attempt,
                finish_reason=exc.kind,
                input_tokens=input_tokens,
                output_tokens=0,
                cost=0.0,
                ok=False,
            )
            raise
        usage = result.usage
        cost = (
            reservation_cost(
                float(_spec.price_per_million),
                usage.input_tokens,
                usage.output_tokens,
            )
            if usage is not None
            else reservation_cost(
                float(_spec.price_per_million), input_tokens, TRANSLATE_RESERVE
            )
        )
        attempts_log.attempt(
            request_id=request_id,
            key=key,
            attempt=attempt,
            finish_reason=result.finish_reason,
            input_tokens=input_tokens,
            output_tokens=usage.output_tokens if usage is not None else 0,
            cost=cost,
            ok=result.ok,
        )
        budget.settle(input_tokens, TRANSLATE_RESERVE, usage)
        if not result.ok or not isinstance(result.output, str) or result.finish_reason == "length":
            return ProviderResult(False, "malformed", None, None)
        parsed = _parse_translation_output(result.output)
        if parsed is None:
            return ProviderResult(False, "malformed", None, None)
        ids = [item["id"] for item in parsed]
        missing = sorted(expected - set(ids))
        duplicated = sorted({item_id for item_id in ids if ids.count(item_id) > 1})
        extra = sorted(set(ids) - expected)
        if missing or duplicated or extra:
            defects = (
                f"missing ids: {missing}; duplicated ids: {duplicated}; "
                f"unexpected ids: {extra}"
            )
            return ProviderResult(False, "malformed", None, None)
        return ProviderResult(True, "stop", parsed, usage)

    def reserve_for(attempt: int) -> None:
        budget.reserve(input_tokens, TRANSLATE_RESERVE * (2 if attempt else 1))

    result = with_retries(call, sleep=sleeper, reserve=reserve_for)
    if not result.ok:
        return None, result.finish_reason
    if not isinstance(result.output, list):
        return None, "malformed"
    return list(result.output), ""


def run_translate(
    tasks: Path,
    texts: Path,
    split: Path,
    sources: Path,
    run_root: Path,
    *,
    run_id: str,
    providers: Mapping[str, Any],
    every_nth: int = 10,
    prompts: Mapping[str, Any],
    budget: Any,
    sleep: Callable[[float], None] | None = None,
    clock: Callable[[], float] | None = None,
) -> dict[str, int]:
    """Этап translate: перевод изданий B с проверкой ID и списком дефектов.

    Переводчику видна только исходная версия как JSON-массив ``{id,text}``;
    целевая версия не показывается. Сегменты — по разделам, затем абзацам, до
    4 096 токенов; одиночный негабаритный абзац отклоняется до вызовов.
    Каждый ID обязан встретиться ровно один раз; ошибки дают один повтор со
    списком дефектов, второй провал исключает задание из парного анализа.
    На каждом ``every_nth``-м QID в порядке хешей перевод повторяется вторым
    переводчиком. Внешним провайдерам запрещены источники без ``send_ok``.
    Веха 4: разбиение на сегменты и упаковка измеряются счётчиком основного
    переводчика (``count_chat``/``count_text``), предотправочная проверка и
    ключи ``texts.lengths`` — счётчиком выбранного переводчика.
    """
    from itersum.evaluation.h10.logs import AttemptLog

    if not providers or "primary" not in providers:
        raise InvalidInputError("translate requires a primary provider")
    system_prompts = prompts.get("translator")
    if not isinstance(system_prompts, dict):
        raise InvalidInputError("prompts: missing translator section")
    events = EventLog(run_root, run_id=run_id, stage="translate", clock=clock)
    events.event("start")
    attempts_log = AttemptLog(run_root, run_id=run_id, clock=clock)
    task_rows = _read_rows(tasks, TASK_FIELDS, ())
    if len({str(row["task_id"]) for row in task_rows}) != len(task_rows):
        raise InvalidInputError(f"duplicate task_id in {tasks}")
    text_rows = _read_rows(texts, TEXT_FIELDS, ())
    by_text_id: dict[str, dict[str, Any]] = {}
    for row in text_rows:
        key = str(row["text_id"])
        if key in by_text_id:
            raise IntegrityError(f"duplicate text_id {key!r} in {texts}")
        by_text_id[key] = row
    split_rows = _read_rows(split, SPLIT_FIELDS_READ, ())
    group_sources: dict[str, set[str]] = {}
    for row in split_rows:
        group = str(row["group_id"])
        if group in group_sources:
            raise IntegrityError(f"duplicate group_id {group!r} in {split}")
        group_sources[group] = {str(s) for s in row["source_ids"]}
    source_rows = _read_rows(sources, SOURCES_REQUIRED, SOURCES_OPTIONAL)
    by_source_id: dict[str, dict[str, Any]] = {}
    for row in source_rows:
        key = str(row["source_id"])
        if key in by_source_id:
            raise IntegrityError(f"duplicate source_id {key!r} in {sources}")
        by_source_id[key] = row
    pairs_path = run_root / "pairs.jsonl"
    pairs_by_id: dict[str, dict[str, Any]] = {}
    if pairs_path.exists():
        for row in _read_rows(pairs_path, PAIR_FIELDS, PAIR_OPTIONAL):
            pairs_by_id[str(row["pair_id"])] = dict(row)
    reviews_path = run_root / "reviews.jsonl"
    reviews_by_id: dict[str, dict[str, Any]] = {}
    if reviews_path.exists():
        for row in _read_rows(reviews_path, REVIEW_FIELDS, REVIEW_OPTIONAL):
            reviews_by_id[str(row["review_id"])] = dict(row)
    existing_texts: dict[str, dict[str, Any]] = {}
    run_texts_path = run_root / "texts.jsonl"
    if run_texts_path.exists():
        for row in _read_rows(run_texts_path, TEXT_FIELDS, ()):
            existing_texts[str(row["text_id"])] = row
    qids = sorted({str(row["qid"]) for row in source_rows if row.get("qid")})
    nth_qids = {qids[index] for index in range(every_nth - 1, len(qids), every_nth)}
    sleeper = sleep if sleep is not None else (lambda _delay: None)
    counts = {
        "rows_in": len(task_rows),
        "rows_ok": 0,
        "rows_excluded": 0,
        "rows_failed": 0,
        "rows_pending": 0,
    }
    pairs_out = [dict(row) for row in pairs_by_id.values()]
    reviews_out = [dict(row) for row in reviews_by_id.values()]
    for task in task_rows:
        if task["track"] != "B":
            counts["rows_excluded"] += 1
            continue
        if task["language"] not in ("en", "ru"):
            raise InvalidInputError(f"task {task['task_id']!r}: language must be en or ru")
        task_id = str(task["task_id"])
        group = str(task["group_id"])
        group_ids = group_sources.get(group)
        if group_ids is None:
            counts["rows_pending"] += 1
            events.event("pending", item_id=task_id, reason="group missing from split")
            continue
        original = by_text_id.get(str(task["reference_id"]))
        if (
            original is None
            or original["role"] != "reference"
            or original["language"] != task["language"]
        ):
            counts["rows_pending"] += 1
            pairs_out.append(
                {
                    "pair_id": _cell_pair_id(task_id, "primary", None),
                    "task_id": task_id,
                    "candidate_id": None,
                    "origin": "primary",
                    "variant": "translation",
                    "bin_ref": task["target_bin"],
                    "bin_cand": task["target_bin"],
                    "status": "pending",
                    "reason": "reference edition missing or language mismatch",
                }
            )
            events.event("pending", item_id=task_id, reason="reference missing")
            continue
        edition_rows = [
            row
            for row in text_rows
            if row["role"] == "source"
            and row["language"] != task["language"]
            and group_ids.intersection(str(s) for s in row["source_ids"])
        ]
        if len(edition_rows) != 1:
            counts["rows_pending"] += 1
            pairs_out.append(
                {
                    "pair_id": _cell_pair_id(task_id, "primary", None),
                    "task_id": task_id,
                    "candidate_id": None,
                    "origin": "primary",
                    "variant": "translation",
                    "bin_ref": task["target_bin"],
                    "bin_cand": task["target_bin"],
                    "status": "pending",
                    "reason": "translation source edition missing or ambiguous",
                }
            )
            events.event("pending", item_id=task_id, reason="translation source missing")
            continue
        edition = edition_rows[0]
        group_qids = sorted(
            {
                str(by_source_id[source]["qid"])
                for source in group_ids
                if source in by_source_id and by_source_id[source].get("qid")
            }
        )
        qid = group_qids[0] if len(group_qids) == 1 else None
        translators: list[tuple[str, Any]] = [("primary", providers["primary"])]
        if qid is not None and qid in nth_qids and "second" in providers:
            translators.append(("second", providers["second"]))
        denied: dict[str, list[str]] = {}
        for _name, translator in translators:
            translator_spec = getattr(translator, "spec", None)
            if translator_spec is None:
                raise InvalidInputError(f"translator {_name!r} has no spec")
            if translator_spec.provider not in LOCAL_PROVIDERS:
                not_cleared = sorted(
                    source
                    for source in edition["source_ids"]
                    if str(source) not in by_source_id
                    or by_source_id[str(source)].get("send_ok") is not True
                )
                if not_cleared:
                    denied[_name] = not_cleared
        system = system_prompts.get(str(task["language"]))
        if not isinstance(system, str):
            raise InvalidInputError(
                f"missing translator prompt for language {task['language']!r}"
            )
        items = _section_items(edition)
        primary = providers["primary"]
        flat: list[dict[str, str]] = []
        oversized = False
        for item in items:
            parts = _split_paragraphs(item, primary.count_text, TRANSLATE_INPUT_CAP)
            if parts is None:
                oversized = True
                break
            flat.extend(parts)
        if oversized:
            for _name, translator in translators:
                translator_spec = getattr(translator, "spec", None)
                family = (
                    translator_spec.family
                    if translator_spec is not None
                    else _name
                )
                pairs_out.append(
                    {
                        "pair_id": _cell_pair_id(task_id, family, None),
                        "task_id": task_id,
                        "candidate_id": None,
                        "origin": family,
                        "variant": "translation",
                        "bin_ref": task["target_bin"],
                        "bin_cand": task["target_bin"],
                        "status": "failed",
                        "reason": "oversized paragraph exceeds translation input cap",
                    }
                )
            events.event("failed", item_id=task_id, reason="oversized paragraph")
            counts["rows_failed"] += 1
            continue
        chunks: list[list[dict[str, str]]] = []
        current: list[dict[str, str]] = []
        for item in flat:
            candidate = [*current, item]
            if primary.count_chat(system, _translation_user(candidate)) <= TRANSLATE_INPUT_CAP:
                current = candidate
                continue
            if current:
                chunks.append(current)
            if primary.count_chat(system, _translation_user([item])) > TRANSLATE_INPUT_CAP:
                oversized = True
                break
            current = [item]
        if not oversized and current:
            chunks.append(current)
        if oversized:
            for _name, translator in translators:
                translator_spec = getattr(translator, "spec", None)
                family = (
                    translator_spec.family
                    if translator_spec is not None
                    else _name
                )
                pairs_out.append(
                    {
                        "pair_id": _cell_pair_id(task_id, family, None),
                        "task_id": task_id,
                        "candidate_id": None,
                        "origin": family,
                        "variant": "translation",
                        "bin_ref": task["target_bin"],
                        "bin_cand": task["target_bin"],
                        "status": "failed",
                        "reason": "oversized paragraph exceeds translation input cap",
                    }
                )
            events.event("failed", item_id=task_id, reason="oversized paragraph")
            counts["rows_failed"] += 1
            continue
        task_failed = False
        for _name, translator in translators:
            translator_spec = getattr(translator, "spec", None)
            assert translator_spec is not None
            family = translator_spec.family
            key = f"{task_id}:{family}"
            if any(
                pair["status"] == "ok"
                and pair["task_id"] == task_id
                and pair["origin"] == family
                and pair["variant"] == "translation"
                for pair in pairs_out
            ):
                continue
            if _name in denied:
                task_failed = True
                pairs_out.append(
                    {
                        "pair_id": _cell_pair_id(task_id, family, None),
                        "task_id": task_id,
                        "candidate_id": None,
                        "origin": family,
                        "variant": "translation",
                        "bin_ref": task["target_bin"],
                        "bin_cand": task["target_bin"],
                        "status": "failed",
                        "reason": (
                            "translation source not cleared for transmission: "
                            + ", ".join(denied[_name])
                        ),
                    }
                )
                events.event("failed", item_id=key, reason="rights denied")
                continue
            collected: dict[str, str] = {}
            chunk_failed = ""
            for chunk_index, chunk in enumerate(chunks):
                parsed, reason = _translate_chunk(
                    translator=translator,
                    spec=translator_spec,
                    system=system,
                    chunk=chunk,
                    key=f"{key}:{chunk_index}",
                    run_id=run_id,
                    budget=budget,
                    attempts_log=attempts_log,
                    sleeper=sleeper,
                )
                if parsed is None:
                    chunk_failed = reason
                    break
                for item in parsed:
                    if item["id"] in collected:
                        chunk_failed = "duplicated id across segments"
                        break
                    collected[item["id"]] = item["text"]
                if chunk_failed:
                    break
            if chunk_failed:
                task_failed = True
                pair_id = _cell_pair_id(task_id, family, None)
                pairs_out.append(
                    {
                        "pair_id": pair_id,
                        "task_id": task_id,
                        "candidate_id": None,
                        "origin": family,
                        "variant": "translation",
                        "bin_ref": task["target_bin"],
                        "bin_cand": task["target_bin"],
                        "status": "failed",
                        "reason": f"translation failed: {chunk_failed}",
                    }
                )
                reviews_out.append(
                    {
                        "review_id": canonical_sha256(
                            ["review", pair_id, "ids_exactness", "v1", "core", "RC"]
                        ),
                        "item_id": pair_id,
                        "reviewer_id": "ids_exactness",
                        "kind": "translation_check",
                        "view": 0,
                        "order": "RC",
                        "status": "failed",
                        "reason": chunk_failed,
                    }
                )
                events.event("failed", item_id=key, reason=chunk_failed)
                continue
            ordered_ids = [item["id"] for item in flat]
            joined = "\n\n".join(collected[item_id] for item_id in ordered_ids)
            text_id = canonical_sha256(
                [
                    "text",
                    "translation",
                    sorted(str(s) for s in edition["source_ids"]),
                    sha256_hex(joined.encode("utf-8")),
                ]
            )
            translation_row: dict[str, Any] = {
                "text_id": text_id,
                "source_ids": sorted(str(s) for s in edition["source_ids"]),
                "language": task["language"],
                "role": "translation",
                "text": joined,
                "sha256": sha256_hex(joined.encode("utf-8")),
                "sections": [],
                "lengths": {translator.lengths_key: translator.count_text(joined)},
            }
            existing_texts[text_id] = translation_row
            pair_id = _cell_pair_id(task_id, family, text_id)
            pairs_out.append(
                {
                    "pair_id": pair_id,
                    "task_id": task_id,
                    "candidate_id": text_id,
                    "origin": family,
                    "variant": "translation",
                    "bin_ref": task["target_bin"],
                    "bin_cand": task["target_bin"],
                    "status": "ok",
                }
            )
            review_id = canonical_sha256(
                ["review", text_id, "ids_exactness", "v1", "core", "RC"]
            )
            reviews_out.append(
                {
                    "review_id": review_id,
                    "item_id": text_id,
                    "reviewer_id": "ids_exactness",
                    "kind": "translation_check",
                    "view": 0,
                    "order": "RC",
                    "status": "ok",
                    "reason": "pass",
                }
            )
            events.event("item", item_id=key, status="ok")
        if task_failed:
            counts["rows_failed"] += 1
        else:
            counts["rows_ok"] += 1
        _flush_translate(
            pairs_path, pairs_out, reviews_path, reviews_out,
            run_texts_path, text_rows, existing_texts,
        )
    pairs_out.sort(key=lambda row: str(row["pair_id"]))
    ok_cells = {
        (str(row["task_id"]), str(row["origin"]))
        for row in pairs_out
        if row["variant"] == "translation" and row["status"] == "ok"
    }
    if ok_cells:
        pairs_out = [
            row
            for row in pairs_out
            if not (
                row["variant"] == "translation"
                and row["status"] != "ok"
                and (str(row["task_id"]), str(row["origin"])) in ok_cells
            )
        ]
    pair_ids = {str(row["pair_id"]) for row in pairs_out}
    text_ids = {str(row["text_id"]) for row in text_rows} | {
        str(key) for key in existing_texts
    }
    reviews_out = [
        row
        for row in reviews_out
        if not (
            row["kind"] == "translation_check"
            and str(row["item_id"]) not in pair_ids
            and str(row["item_id"]) not in text_ids
        )
    ]
    if pairs_out:
        _write_rows(pairs_path, _dedup_last(pairs_out, "pair_id"))
    if reviews_out:
        _write_rows(reviews_path, _dedup_last(reviews_out, "review_id"))
    merged_texts: dict[str, dict[str, Any]] = {
        str(row["text_id"]): row for row in text_rows
    }
    merged_texts.update(existing_texts)
    _write_rows(
        run_texts_path,
        [merged_texts[key] for key in sorted(merged_texts)],
    )
    events.event("exit", **counts)
    return counts


COMPARISON_FIELDS = ("comparison_id", "task_id", "left_pair", "right_pair", "stratum")
LINKS_FIELDS = ("qid", "linked_qids")
RATIO_LOW = 0.67
RATIO_HIGH = 1.5


def _page_qid(
    sources_by_id: Mapping[str, Mapping[str, Any]], source_ids: Sequence[str]
) -> str | None:
    qids = {
        str(sources_by_id[str(source)]["qid"])
        for source in source_ids
        if str(source) in sources_by_id and sources_by_id[str(source)].get("qid")
    }
    if len(qids) != 1:
        return None
    return next(iter(qids))


def run_compare(
    tasks: Path,
    texts: Path,
    sources: Path,
    links: Path,
    run_root: Path,
    *,
    run_id: str,
    tokenizer: Callable[[str], int],
    clock: Callable[[], float] | None = None,
) -> dict[str, int]:
    """Этап compare: якоря C → три страницы-кандидата и три сравнения.

    Категории: прямая ссылка, тот же класс без прямой связи (прокси —
    ``topic_id``), другой домен. Отношение длин кандидата к якорю обязано
    лежать в [0.67, 1.5]; выбор в порядке хешей QID, без якоря и дублей.
    Невыполнимый якорь — ``pending`` с записью в ``exclusions`` (замена до
    оценки). Сравнения: W5-против-W5 — ``hard``, остальные ``easy``; пары в
    каноническом порядке ID. Метрики не участвуют в выборе.
    """
    events = EventLog(run_root, run_id=run_id, stage="compare", clock=clock)
    events.event("start")
    task_rows = _read_rows(tasks, TASK_FIELDS, ())
    if len({str(row["task_id"]) for row in task_rows}) != len(task_rows):
        raise InvalidInputError(f"duplicate task_id in {tasks}")
    text_rows = _read_rows(texts, TEXT_FIELDS, ())
    by_text_id: dict[str, dict[str, Any]] = {}
    for row in text_rows:
        key = str(row["text_id"])
        if key in by_text_id:
            raise IntegrityError(f"duplicate text_id {key!r} in {texts}")
        by_text_id[key] = row
    source_rows = _read_rows(sources, SOURCES_REQUIRED, SOURCES_OPTIONAL)
    sources_by_id: dict[str, Mapping[str, Any]] = {}
    for row in source_rows:
        key = str(row["source_id"])
        if key in sources_by_id:
            raise IntegrityError(f"duplicate source_id {key!r} in {sources}")
        sources_by_id[key] = row
    links_rows = _read_rows(links, LINKS_FIELDS, ())
    linked_by_qid: dict[str, set[str]] = {}
    for row in links_rows:
        qid = str(row["qid"])
        if qid in linked_by_qid:
            raise IntegrityError(f"duplicate qid {qid!r} in {links}")
        linked_by_qid[qid] = {str(item) for item in row["linked_qids"]}
    pairs_path = run_root / "pairs.jsonl"
    existing_pairs: dict[str, dict[str, Any]] = {}
    if pairs_path.exists():
        for row in _read_rows(pairs_path, PAIR_FIELDS, PAIR_OPTIONAL):
            existing_pairs[str(row["pair_id"])] = row
    comparisons_path = run_root / "comparisons.jsonl"
    existing_comparisons: dict[str, dict[str, Any]] = {}
    if comparisons_path.exists():
        for row in _read_rows(comparisons_path, COMPARISON_FIELDS, ()):
            existing_comparisons[str(row["comparison_id"])] = row
    exclusions_path = run_root / "exclusions.jsonl"
    existing_exclusions: dict[str, dict[str, Any]] = {}
    if exclusions_path.exists():
        for row in _read_rows(
            exclusions_path,
            ("event_id", "stage", "item_id", "reason", "detail"),
            ("replacement_id",),
        ):
            existing_exclusions[str(row["event_id"])] = row
    counts = {
        "rows_in": len(task_rows),
        "rows_ok": 0,
        "rows_excluded": 0,
        "rows_failed": 0,
        "rows_pending": 0,
    }
    pairs_out = [dict(row) for row in existing_pairs.values()]
    comparisons_out = [dict(row) for row in existing_comparisons.values()]
    exclusions_out = [dict(row) for row in existing_exclusions.values()]
    for task in task_rows:
        if task["track"] != "C":
            counts["rows_excluded"] += 1
            continue
        if task["language"] not in ("en", "ru"):
            raise InvalidInputError(f"task {task['task_id']!r}: language must be en or ru")
        task_id = str(task["task_id"])
        existing_ids = {
            str(row["comparison_id"])
            for row in comparisons_out
            if row["task_id"] == task_id
        }
        if existing_ids:
            counts["rows_ok"] += 1
            continue
        anchor = by_text_id.get(str(task["reference_id"]))
        if (
            anchor is None
            or anchor["role"] != "anchor"
            or anchor["language"] != task["language"]
        ):
            counts["rows_pending"] += 1
            events.event("pending", item_id=task_id, reason="anchor missing")
            continue
        anchor_qid = _page_qid(sources_by_id, anchor["source_ids"])
        anchor_topic: Any = None
        anchor_domain: Any = None
        for source in anchor["source_ids"]:
            source_row = sources_by_id.get(str(source))
            if source_row is not None:
                anchor_topic = anchor_topic or source_row.get("topic_id")
                anchor_domain = anchor_domain or source_row.get("domain")
        if anchor_qid is None:
            counts["rows_pending"] += 1
            events.event("pending", item_id=task_id, reason="anchor qid missing")
            continue
        anchor_len = tokenizer(str(anchor["text"]))
        if anchor_len <= 0:
            raise InvalidInputError(f"task {task_id}: empty anchor text")
        pool: dict[str, dict[str, Any]] = {}
        for row in text_rows:
            if row["role"] != "source" or row["language"] != task["language"]:
                continue
            page_qid = _page_qid(sources_by_id, row["source_ids"])
            if page_qid is None or page_qid == anchor_qid:
                continue
            if page_qid in pool:
                raise IntegrityError(
                    f"task {task_id}: multiple pages for qid {page_qid!r}"
                )
            pool[page_qid] = row
        linked_qids = linked_by_qid.get(anchor_qid, set())
        by_topic: dict[str, dict[str, Any]] = {}
        for qid, row in pool.items():
            topic = None
            for source in row["source_ids"]:
                source_row = sources_by_id.get(str(source))
                if source_row is not None:
                    topic = topic or source_row.get("topic_id")
            if topic is not None:
                by_topic.setdefault(str(topic), {})[qid] = row
        ratio_ok: dict[str, bool] = {}
        for qid, row in pool.items():
            length = tokenizer(str(row["text"]))
            ratio = length / anchor_len
            ratio_ok[qid] = RATIO_LOW <= ratio <= RATIO_HIGH

        def pick(candidates: Iterable[str], _ratio_ok: Mapping[str, bool] = ratio_ok) -> str | None:
            for qid in sorted(candidates):
                if _ratio_ok.get(qid) is True:
                    return qid
            return None

        linked = pick(linked_qids)
        same_class = pick(
            [qid for qid in by_topic.get(str(anchor_topic), {}) if qid not in linked_qids]
        ) if anchor_topic is not None else None
        different = pick(
            [
                qid
                for qid in pool
                if qid != linked
                and qid != same_class
                and any(
                    sources_by_id.get(str(source), {}).get("domain") != anchor_domain
                    for source in pool[qid]["source_ids"]
                )
            ]
        )
        categories = [("linked", linked), ("same_class", same_class), ("different", different)]
        missing = [name for name, qid in categories if qid is None]
        if missing:
            counts["rows_pending"] += 1
            reason = f"infeasible anchor: no {', '.join(missing)} candidate"
            exclusions_out.append(
                {
                    "event_id": _exclusion_id("compare", task_id, reason, ""),
                    "stage": "compare",
                    "item_id": task_id,
                    "reason": reason,
                    "detail": "",
                }
            )
            events.event("pending", item_id=task_id, reason=reason)
            continue
        picked = {name: pool[qid] for name, qid in categories if qid is not None}
        variant_by_category = {"linked": "related", "same_class": "related", "different": "distant"}
        pair_by_category: dict[str, str] = {}
        for name, row in picked.items():
            qid = next(
                str(qid)
                for qid, candidate in pool.items()
                if candidate["text_id"] == row["text_id"]
            )
            pair_id = canonical_sha256(
                ["pair", task_id, qid, str(row["text_id"])]
            )
            pair_by_category[name] = pair_id
            pairs_out.append(
                {
                    "pair_id": pair_id,
                    "task_id": task_id,
                    "candidate_id": row["text_id"],
                    "origin": qid,
                    "variant": variant_by_category[name],
                    "bin_ref": task["target_bin"],
                    "bin_cand": task["target_bin"],
                    "status": "ok",
                }
            )
        for left_name, right_name, stratum in (
            ("linked", "same_class", "hard"),
            ("linked", "different", "easy"),
            ("same_class", "different", "easy"),
        ):
            left, right = sorted(
                [pair_by_category[left_name], pair_by_category[right_name]]
            )
            comparison_id = canonical_sha256(["comparison", [left, right]])
            comparisons_out.append(
                {
                    "comparison_id": comparison_id,
                    "task_id": task_id,
                    "left_pair": left,
                    "right_pair": right,
                    "stratum": stratum,
                }
            )
        counts["rows_ok"] += 1
        events.event("item", item_id=task_id, status="ok")
    pairs_out.sort(key=lambda row: str(row["pair_id"]))
    comparisons_out.sort(key=lambda row: str(row["comparison_id"]))
    if pairs_out:
        _write_rows(pairs_path, pairs_out)
    if comparisons_out:
        _write_rows(comparisons_path, comparisons_out)
    if exclusions_out:
        _write_rows(exclusions_path, exclusions_out)
    events.event("exit", **counts)
    return counts


JUDGE_RESERVE = 4096
COVERAGE_REQUEST = {
    "en": "For this item, also return coverage and support as integers from 0 to 10.",
    "ru": "Для этого задания также верните coverage и support целыми числами от 0 до 10.",
}


def _judge_verdict_values(
    verdict: Any, *, need_coverage: bool, is_comparison: bool
) -> dict[str, Any] | None:
    """Проверить поля вердикта-словаря; некорректный вердикт — None."""
    if not isinstance(verdict, dict):
        return None
    reason = verdict.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        return None
    if is_comparison:
        choice = verdict.get("choice")
        if choice not in ("left", "right", "tie", "insufficient"):
            return None
        return {"reason": reason, "choice": choice}
    score = verdict.get("score")
    if isinstance(score, bool) or not isinstance(score, int) or not 0 <= score <= 10:
        return None
    parsed: dict[str, Any] = {"reason": reason, "score": score}
    if need_coverage:
        for field in ("coverage", "support"):
            value = verdict.get(field)
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 10:
                return None
            parsed[field] = value
    return parsed


def _judge_verdict(
    output: str, *, need_coverage: bool, is_comparison: bool
) -> dict[str, Any] | None:
    """Разобрать JSON-вердикт судьи; проза, булевы значения и 11 отклоняются."""
    try:
        verdict = json.loads(output)
    except ValueError:
        return None
    return _judge_verdict_values(
        verdict, need_coverage=need_coverage, is_comparison=is_comparison
    )


def _judge_call(
    *,
    judge: Any,
    spec: Any,
    rendered: str,
    key: str,
    run_id: str,
    view: int,
    order: str,
    budget: Any,
    attempts_log: Any,
    sleeper: Callable[[float], None],
    need_coverage: bool,
    is_comparison: bool,
) -> tuple[dict[str, Any] | None, str]:
    """Один вызов судьи с повторами; возвращает (вердикт, причина провала).

    Веха 4: обзор — одно пользовательское сообщение (``system=None``);
    предотправочный подсчёт — ``judge.count_chat`` по чат-шаблону судьи.
    """
    input_tokens = judge.count_chat(None, rendered)
    last_request_id = [""]

    def call(
        attempt: int,
        _judge: Any = judge,
        _spec: Any = spec,
    ) -> ProviderResult:
        fingerprint = CallFingerprint(
            role="judge",
            model=str(_spec.name),
            revision=_spec.revision,
            parameters=(("temperature", 0),),
            view=view,
            order=order,
            limits=(input_tokens, JUDGE_RESERVE),
            input_sha256=canonical_sha256({"system": None, "user": rendered}),
        )
        request_id = canonical_sha256(
            ["request", run_id, key, attempt, fingerprint.digest()]
        )
        last_request_id[0] = request_id
        try:
            result = _judge(attempt, fingerprint, system=None, user=rendered)
        except TransientFailure as exc:
            attempts_log.attempt(
                request_id=request_id,
                key=key,
                attempt=attempt,
                finish_reason=exc.kind,
                input_tokens=input_tokens,
                output_tokens=0,
                cost=0.0,
                ok=False,
            )
            raise
        usage = result.usage
        cost = (
            reservation_cost(
                float(_spec.price_per_million),
                usage.input_tokens,
                usage.output_tokens,
            )
            if usage is not None
            else reservation_cost(
                float(_spec.price_per_million), input_tokens, JUDGE_RESERVE
            )
        )
        attempts_log.attempt(
            request_id=request_id,
            key=key,
            attempt=attempt,
            finish_reason=result.finish_reason,
            input_tokens=input_tokens,
            output_tokens=usage.output_tokens if usage is not None else 0,
            cost=cost,
            ok=result.ok,
        )
        budget.settle(input_tokens, JUDGE_RESERVE, usage)
        if not result.ok or result.finish_reason == "length":
            return ProviderResult(False, "malformed", None, None)
        output = result.output
        if isinstance(output, str):
            parsed = _judge_verdict(
                output, need_coverage=need_coverage, is_comparison=is_comparison
            )
        else:
            parsed = _judge_verdict_values(
                output, need_coverage=need_coverage, is_comparison=is_comparison
            )
        if parsed is None:
            return ProviderResult(False, "malformed", None, None)
        return ProviderResult(True, "stop", parsed, usage)

    def reserve_for(attempt: int) -> None:
        budget.reserve(input_tokens, JUDGE_RESERVE * (2 if attempt else 1))

    result = with_retries(call, sleep=sleeper, reserve=reserve_for)
    if not result.ok or not isinstance(result.output, dict):
        return None, result.finish_reason
    return dict(result.output), last_request_id[0]


def run_review(
    pairs: Path,
    comparisons: Path,
    texts: Path,
    tasks: Path,
    run_root: Path,
    *,
    run_id: str,
    providers: Mapping[str, Any],
    prompts: Mapping[str, Any],
    budget: Any,
    mask_fn: Callable[[str], tuple[str, bool]] | None = None,
    sleep: Callable[[float], None] | None = None,
    clock: Callable[[], float] | None = None,
) -> dict[str, int]:
    """Этап review: слепые модельные оценки пар A/B и сравнений C.

    Для A/B — три вида на судью (порядки RC, CR, RC), отдельный диалог на
    вид, оба текста целиком; для B дополнительно coverage и support. Для C —
    два порядка на судью (LR, RL) со сменой текстов местами и отображением
    выбора обратно в канонические ID. Требуется JSON без постороннего текста:
    непустой reason, целые оценки 0–10 (булевы и 11 отклоняются). Маскировка
    идентификаторов генераторов: подстановки и компрометация ослепления
    записываются в ``lineage.jsonl``; оригиналы сохраняются для подсчёта.
    """
    from itersum.evaluation.h10.logs import AttemptLog

    if not providers:
        raise InvalidInputError("no judge providers")
    review_prompts = prompts.get("review")
    ab_prompts = prompts.get("ab")
    c_prompts = prompts.get("c")
    views = prompts.get("views")
    if (
        not isinstance(review_prompts, dict)
        or not isinstance(ab_prompts, dict)
        or not isinstance(c_prompts, dict)
        or not isinstance(views, list)
        or len(views) < 3
    ):
        raise InvalidInputError("prompts: review/ab/c sections and views list required")
    masker = mask_fn if mask_fn is not None else (lambda text: (text, False))
    sleeper = sleep if sleep is not None else (lambda _delay: None)
    events = EventLog(run_root, run_id=run_id, stage="review", clock=clock)
    events.event("start")
    attempts_log = AttemptLog(run_root, run_id=run_id, clock=clock)
    pair_rows = _read_rows(pairs, PAIR_FIELDS, PAIR_OPTIONAL)
    comparison_rows = _read_rows(comparisons, COMPARISON_FIELDS, ())
    text_rows = _read_rows(texts, TEXT_FIELDS, ())
    by_text_id: dict[str, dict[str, Any]] = {}
    for row in text_rows:
        key = str(row["text_id"])
        if key in by_text_id:
            raise IntegrityError(f"duplicate text_id {key!r} in {texts}")
        by_text_id[key] = row
    task_rows = _read_rows(tasks, TASK_FIELDS, ())
    tasks_by_id: dict[str, dict[str, Any]] = {}
    for row in task_rows:
        key = str(row["task_id"])
        if key in tasks_by_id:
            raise IntegrityError(f"duplicate task_id {key!r} in {tasks}")
        tasks_by_id[key] = row
    reviews_path = run_root / "reviews.jsonl"
    existing_reviews: dict[str, dict[str, Any]] = {}
    if reviews_path.exists():
        for row in _read_rows(reviews_path, REVIEW_FIELDS, REVIEW_OPTIONAL):
            existing_reviews[str(row["review_id"])] = row
    lineage_path = run_root / "lineage.jsonl"
    prior_lineage: list[dict[str, Any]] = []
    if lineage_path.exists():
        prior_lineage = _read_rows(lineage_path, LINEAGE_FIELDS, ())
    lineage_ids = {str(row["item_id"]) for row in prior_lineage}
    lineage_out = [dict(row) for row in prior_lineage]
    counts = {
        "rows_in": 0,
        "rows_ok": 0,
        "rows_excluded": 0,
        "rows_failed": 0,
        "rows_pending": 0,
    }
    reviews_out = [dict(row) for row in existing_reviews.values()]
    judge_families = sorted(providers)
    for pair in pair_rows:
        if pair["status"] != "ok":
            counts["rows_excluded"] += 1
            continue
        counts["rows_in"] += 1
        variant = str(pair["variant"])
        if variant not in ("core", "translation"):
            counts["rows_excluded"] += 1
            continue
        pair_id = str(pair["pair_id"])
        task = tasks_by_id.get(str(pair["task_id"]))
        language = str(task["language"]) if task is not None else "en"
        if language not in ("en", "ru"):
            raise InvalidInputError(f"pair {pair_id}: language must be en or ru")
        reference_row = by_text_id.get(str(task["reference_id"])) if task is not None else None
        candidate_row = by_text_id.get(str(pair["candidate_id"]))
        candidate_ok = candidate_row is not None and (
            candidate_row["role"] == "candidate"
            or (variant == "translation" and candidate_row["role"] == "translation")
        )
        if reference_row is None or reference_row["role"] != "reference" or not candidate_ok:
            counts["rows_failed"] += 1
            events.event("failed", item_id=pair_id, reason="pair texts missing")
            continue
        assert candidate_row is not None  # candidate_ok гарантирует наличие
        order_names = ("RC", "CR", "RC")
        payloads = [
            {"reference": reference_row["text"], "candidate": candidate_row["text"]},
            {"candidate": candidate_row["text"], "reference": reference_row["text"]},
            {"reference": reference_row["text"], "candidate": candidate_row["text"]},
        ]
        item_failed = False
        for family in judge_families:
            judge = providers[family]
            judge_spec = getattr(judge, "spec", None)
            if judge_spec is None:
                raise InvalidInputError(f"judge {family!r} has no spec")
            rubric = ab_prompts[language]
            review_text = review_prompts[language]
            for view, order in enumerate(order_names):
                instruction = sha256_hex(str(views[view]).encode("utf-8"))
                expected_id = canonical_sha256(
                    ["review", pair_id, family, instruction, variant, order]
                )
                if expected_id in {str(r["review_id"]) for r in reviews_out}:
                    continue
                masked_payload: dict[str, str] = {}
                substitutions: list[str] = []
                for name, text in payloads[view].items():
                    masked, compromised = masker(str(text))
                    masked_payload[name] = masked
                    if masked != text:
                        substitutions.append(name)
                        if compromised and "compromised_blinding" not in substitutions:
                            substitutions.append("compromised_blinding")
                if substitutions:
                    flags = ["masked"]
                    if "compromised_blinding" in substitutions:
                        flags.append("compromised_blinding")
                    row_id = canonical_sha256(["mask", pair_id, family, str(view)])
                    if row_id not in lineage_ids:
                        lineage_ids.add(row_id)
                        lineage_out.append(
                            {
                                "item_id": row_id,
                                "parent_ids": [pair_id],
                                "operation": "mask",
                                "flags": flags,
                            }
                        )
                user_parts = [review_text, rubric]
                if variant == "translation":
                    user_parts.append(COVERAGE_REQUEST[language])
                user_parts.extend(
                    [
                        str(views[view]),
                        json.dumps(masked_payload, ensure_ascii=False, separators=(",", ":")),
                    ]
                )
                user = "\n".join(user_parts)
                input_tokens = judge.count_chat(None, user)
                try:
                    check_send(
                        int(judge_spec.context_cap), input_tokens, JUDGE_RESERVE
                    )
                except BudgetError as exc:
                    item_failed = True
                    reviews_out.append(
                        {
                            "review_id": expected_id,
                            "item_id": pair_id,
                            "reviewer_id": family,
                            "kind": "model",
                            "view": view,
                            "order": order,
                            "status": "failed",
                            "reason": f"cell unavailable: {exc}",
                        }
                    )
                    events.event(
                        "failed",
                        item_id=f"{pair_id}:{family}:{view}",
                        reason="cell unavailable",
                    )
                    continue
                parsed, request_id = _judge_call(
                    judge=judge,
                    spec=judge_spec,
                    rendered=user,
                    key=f"{pair_id}:{family}:{view}",
                    run_id=run_id,
                    view=view,
                    order=order,
                    budget=budget,
                    attempts_log=attempts_log,
                    sleeper=sleeper,
                    need_coverage=variant == "translation",
                    is_comparison=False,
                )
                if parsed is None:
                    item_failed = True
                    events.event(
                        "failed",
                        item_id=f"{pair_id}:{family}:{view}",
                        reason="judge output invalid",
                    )
                    continue
                review_row: dict[str, Any] = {
                    "review_id": expected_id,
                    "item_id": pair_id,
                    "reviewer_id": family,
                    "kind": "model",
                    "view": view,
                    "order": order,
                    "status": "ok",
                    "reason": parsed["reason"],
                    "request_id": request_id,
                }
                if "score" in parsed:
                    review_row["score"] = parsed["score"]
                if "coverage" in parsed:
                    review_row["coverage"] = parsed["coverage"]
                    review_row["support"] = parsed["support"]
                reviews_out.append(review_row)
        if item_failed:
            counts["rows_failed"] += 1
        else:
            counts["rows_ok"] += 1
        _write_rows(
            reviews_path,
            sorted(reviews_out, key=lambda row: str(row["review_id"])),
        )
    for comparison in comparison_rows:
        counts["rows_in"] += 1
        comparison_id = str(comparison["comparison_id"])
        task = tasks_by_id.get(str(comparison["task_id"]))
        if task is None or task["track"] != "C":
            raise InvalidInputError(
                f"comparison {comparison_id}: task missing or not track C"
            )
        language = str(task["language"])
        if language not in ("en", "ru"):
            raise InvalidInputError(f"comparison {comparison_id}: language must be en or ru")
        anchor_row = by_text_id.get(str(task["reference_id"]))
        left_pair = next(
            (p for p in pair_rows if str(p["pair_id"]) == str(comparison["left_pair"])),
            None,
        )
        right_pair = next(
            (p for p in pair_rows if str(p["pair_id"]) == str(comparison["right_pair"])),
            None,
        )
        if (
            anchor_row is None
            or anchor_row["role"] != "anchor"
            or left_pair is None
            or right_pair is None
        ):
            counts["rows_failed"] += 1
            events.event("failed", item_id=comparison_id, reason="comparison texts missing")
            continue
        left_text = by_text_id.get(str(left_pair["candidate_id"]))
        right_text = by_text_id.get(str(right_pair["candidate_id"]))
        if left_text is None or right_text is None:
            counts["rows_failed"] += 1
            events.event("failed", item_id=comparison_id, reason="comparison texts missing")
            continue
        orders = ("LR", "RL")
        base = {
            "anchor": str(anchor_row["text"]),
            "left": str(left_text["text"]),
            "right": str(right_text["text"]),
        }
        item_failed = False
        for family in judge_families:
            judge = providers[family]
            judge_spec = getattr(judge, "spec", None)
            if judge_spec is None:
                raise InvalidInputError(f"judge {family!r} has no spec")
            for view, order in enumerate(orders):
                expected_id = canonical_sha256(
                    ["review", comparison_id, family, "c", "c", order]
                )
                if expected_id in {str(r["review_id"]) for r in reviews_out}:
                    continue
                payload = (
                    dict(base)
                    if view == 0
                    else {"anchor": base["anchor"], "left": base["right"], "right": base["left"]}
                )
                masked_c_payload: dict[str, str] = {}
                for name, text in payload.items():
                    masked, _compromised = masker(str(text))
                    masked_c_payload[name] = masked
                user = "\n".join(
                    [
                        c_prompts[language],
                        json.dumps(
                            masked_c_payload, ensure_ascii=False, separators=(",", ":")
                        ),
                    ]
                )
                parsed, request_id = _judge_call(
                    judge=judge,
                    spec=judge_spec,
                    rendered=user,
                    key=f"{comparison_id}:{family}:{view}",
                    run_id=run_id,
                    view=view,
                    order=order,
                    budget=budget,
                    attempts_log=attempts_log,
                    sleeper=sleeper,
                    need_coverage=False,
                    is_comparison=True,
                )
                if parsed is None:
                    item_failed = True
                    events.event(
                        "failed",
                        item_id=f"{comparison_id}:{family}:{view}",
                        reason="judge output invalid",
                    )
                    continue
                choice = str(parsed["choice"])
                canonical_choice = choice
                if choice in ("left", "right") and view == 1:
                    canonical_choice = "right" if choice == "left" else "left"
                reviews_out.append(
                    {
                        "review_id": expected_id,
                        "item_id": comparison_id,
                        "reviewer_id": family,
                        "kind": "model",
                        "view": view,
                        "order": order,
                        "status": "ok",
                        "choice": canonical_choice,
                        "reason": parsed["reason"],
                        "request_id": request_id,
                    }
                )
        if item_failed:
            counts["rows_failed"] += 1
        else:
            counts["rows_ok"] += 1
        _write_rows(
            reviews_path,
            sorted(reviews_out, key=lambda row: str(row["review_id"])),
        )
    reviews_out.sort(key=lambda row: str(row["review_id"]))
    if reviews_out:
        _write_rows(reviews_path, reviews_out)
    if lineage_out:
        _write_rows(lineage_path, lineage_out)
    events.event("exit", **counts)
    return counts


LABELS_FIELDS = ("item_id", "n_valid", "status")
LABELS_OPTIONAL = (
    "mistral",
    "glm",
    "quality",
    "human",
    "choice",
    "human_choice",
    "reason",
)
FACTS_FIELDS = ("item_id", "reviewer_id", "coverage", "support")
AGREEMENT_FIELDS = ("item_id", "n_valid", "status")


def _median(values: Sequence[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def run_aggregate(
    reviews: Path,
    pairs: Path,
    comparisons: Path,
    run_root: Path,
    *,
    run_id: str,
    clock: Callable[[], float] | None = None,
) -> dict[str, int]:
    """Этап aggregate: отзывы → labels, facts и agreement (модельная часть).

    A/B: медиана каждого судьи по видам, делённая на 10; ``quality`` — среднее
    двух судей, требуется шесть из шести ответов, пять из шести не дают
    ``quality``. Пропуски нулём не подменяются. B: медианы coverage/support в
    ``facts``. C: консенсус — только четыре одинаковых решения (включая
    ничью), ``insufficient`` даёт неопределённость; несогласие — не провал.
    Человеческая часть: среднее первых двух оценок / 10; ``human_choice``
    требует совпадения двух читателей.
    """
    events = EventLog(run_root, run_id=run_id, stage="aggregate", clock=clock)
    events.event("start")
    review_rows = _read_rows(reviews, REVIEW_FIELDS, REVIEW_OPTIONAL)
    pair_rows = _read_rows(pairs, PAIR_FIELDS, PAIR_OPTIONAL)
    comparison_rows = _read_rows(comparisons, COMPARISON_FIELDS, ())
    items: list[tuple[str, str]] = []  # (item_id, track: "ab"/"c")
    for pair in pair_rows:
        if pair["status"] != "ok":
            continue
        items.append((str(pair["pair_id"]), "ab"))
    for comparison in comparison_rows:
        items.append((str(comparison["comparison_id"]), "c"))
    model_reviews: dict[str, list[dict[str, Any]]] = {}
    human_reviews: dict[str, list[dict[str, Any]]] = {}
    for row in review_rows:
        item_id = str(row["item_id"])
        target = model_reviews if row["kind"] == "model" else human_reviews
        target.setdefault(item_id, []).append(row)
    labels: list[dict[str, Any]] = []
    facts: list[dict[str, Any]] = []
    agreement: list[dict[str, Any]] = []
    counts = {"rows_in": len(items), "rows_ok": 0, "rows_excluded": 0,
              "rows_failed": 0, "rows_pending": 0}
    for item_id, track in items:
        model_rows = model_reviews.get(item_id, [])
        human_rows = human_reviews.get(item_id, [])
        if track == "ab":
            scores_by_judge: dict[str, list[float]] = {}
            for row in model_rows:
                if row.get("score") is not None:
                    scores_by_judge.setdefault(str(row["reviewer_id"]), []).append(
                        float(row["score"])
                    )
            n_valid = sum(len(scores) for scores in scores_by_judge.values())
            label: dict[str, Any] = {"item_id": item_id, "n_valid": n_valid, "status": "ok"}
            agreement_row: dict[str, Any] = {"item_id": item_id, "n_valid": n_valid, "status": "ok"}
            medians: dict[str, float] = {}
            for judge in sorted(scores_by_judge):
                median = _median(scores_by_judge[judge])
                if median is not None:
                    value = median / 10.0
                    medians[judge] = value
                    label[judge] = value
                    agreement_row[judge] = value
            if len(medians) == 2 and n_valid == 6:
                label["quality"] = (medians["glm"] + medians["mistral"]) / 2.0
            else:
                label["status"] = "failed"
                label["reason"] = f"{n_valid} of 6 model responses"
                agreement_row["status"] = "failed"
            coverage_by_judge: dict[str, list[float]] = {}
            support_by_judge: dict[str, list[float]] = {}
            for row in model_rows:
                if row.get("coverage") is not None and row.get("support") is not None:
                    coverage_by_judge.setdefault(str(row["reviewer_id"]), []).append(
                        float(row["coverage"])
                    )
                    support_by_judge.setdefault(str(row["reviewer_id"]), []).append(
                        float(row["support"])
                    )
            for judge in sorted(coverage_by_judge):
                coverage = _median(coverage_by_judge[judge])
                support = _median(support_by_judge[judge])
                if coverage is not None and support is not None:
                    facts.append(
                        {
                            "item_id": item_id,
                            "reviewer_id": judge,
                            "coverage": coverage,
                            "support": support,
                        }
                    )
            human_scores = [
                float(row["score"])
                for row in sorted(
                    human_rows, key=lambda row: (int(row["view"]), str(row["reviewer_id"]))
                )
                if row.get("score") is not None
            ]
            if len(human_scores) >= 2:
                label["human"] = (human_scores[0] + human_scores[1]) / 20.0
        else:
            choices = [
                str(row["choice"])
                for row in model_rows
                if row.get("choice") in ("left", "right", "tie", "insufficient")
            ]
            n_valid = len(choices)
            label = {"item_id": item_id, "n_valid": n_valid, "status": "ok"}
            agreement_row = {"item_id": item_id, "n_valid": n_valid, "status": "ok"}
            if "insufficient" in choices:
                label["reason"] = "indeterminate: insufficient evidence"
            elif n_valid == 4 and len(set(choices)) == 1:
                label["choice"] = choices[0]
                agreement_row["choice"] = choices[0]
            else:
                label["reason"] = "no consensus"
            human_choices = [
                str(row["choice"])
                for row in human_rows
                if row.get("choice") in ("left", "right", "tie")
            ]
            if len(human_choices) == 2 and human_choices[0] == human_choices[1]:
                label["human_choice"] = human_choices[0]
        if label["status"] == "ok":
            counts["rows_ok"] += 1
        else:
            counts["rows_failed"] += 1
        labels.append(label)
        agreement.append(agreement_row)
    labels.sort(key=lambda row: str(row["item_id"]))
    agreement.sort(key=lambda row: str(row["item_id"]))
    facts.sort(key=lambda row: (str(row["item_id"]), str(row["reviewer_id"])))
    if labels:
        _write_rows(run_root / "labels.jsonl", labels)
    if facts:
        _write_rows(run_root / "facts.jsonl", facts)
    if agreement:
        _write_rows(run_root / "agreement.jsonl", agreement)
    events.event("exit", **counts)
    return counts
