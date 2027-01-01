"""H10-D5a: этап score → ``scores.parquet`` по контракту D4a (веха 3).

Для каждой пары ``ok`` и каждой конфигурации ``analysis.models``, применимой
к языку пары, вычисляется одна ячейка ``(pair_id, model, revision, layer,
mode)``: токенизация D5a с обрамлением, план режима (full/window/prefix),
жадные P/R/F1. Статусы: ``ok``, ``overflow`` (full не помещается — без
оконного запасного пути), ``excluded`` (пара, отсутствие текста, пустая
сторона, язык), ``failed`` (ошибка адаптера, неконечное значение). Кодировки
чанков переиспользуются по хешу ID в пределах (модель, слой): короткие
стороны делят одну кодировку между режимами. ``--resume`` пропускает
корректные ячейки по ключу и хешу входа из ``score_inputs.json``; паркет
пишется атомарно через ленивый pyarrow; float64 без округления и без
подстановки нуля. События — по дисциплине D6a, счётчики
``rows_in = ok + excluded + failed + pending``.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from itersum.evaluation.h10.canonical import canonical_sha256
from itersum.evaluation.h10.contracts import MODEL_BY_ID, MODELS, ConfigRef, parse_config
from itersum.evaluation.h10.encoders import applicable
from itersum.evaluation.h10.errors import IntegrityError, InvalidInputError
from itersum.evaluation.h10.logs import EventLog
from itersum.evaluation.h10.matching import (
    EmptySideError,
    SideOverflowError,
    greedy_f1,
    plan_side,
)
from itersum.evaluation.h10.stages import _exclusion_id
from itersum.evaluation.h10.tables import (
    PAIR_FIELDS,
    PAIR_OPTIONAL,
    SCORE_FIELDS,
    SCORE_OPTIONAL,
    TASK_FIELDS,
    TEXT_FIELDS,
    read_table,
)

WRITTEN_FIELDS = (
    "pair_id",
    "model",
    "revision",
    "layer",
    "mode",
    "limit",
    "n_ref",
    "n_cand",
    "windows_ref",
    "windows_cand",
    "p",
    "r",
    "f1",
    "elapsed_ms",
    "peak_bytes",
    "status",
    "reason",
)
INPUTS_FILE = "score_inputs.json"
_REASON_LIMIT = 200


class AdapterFactory(Protocol):
    """Фабрика адаптеров D5a: ``handle(key)`` → хэндл модели (H10-D5a)."""

    def handle(self, model_key: str) -> Any: ...


def full_inventory() -> tuple[ConfigRef, ...]:
    """Полное объединение конфигураций D5a: 180 записей (156 на язык).

    Современные gte/bge — full/window/prefix по всем слоям; прежние
    mbert/xlmr/mnli/rosberta — только window. Сортировка каноническая
    ``(model_id, revision, layer, mode)``.
    """
    configs: list[str] = []
    for key, spec in MODELS.items():
        modes = ("full", "window", "prefix") if spec.modern else ("window",)
        for layer in range(spec.layers[0], spec.layers[1] + 1):
            for mode in modes:
                configs.append(f"{key}:{layer}:{mode}")
    return tuple(
        sorted(
            (parse_config(text) for text in configs),
            key=lambda ref: (ref.model_id, ref.revision, ref.layer, ref.mode),
        )
    )


def _chunk_key(chunks: Sequence[Sequence[int]]) -> str:
    return canonical_sha256({"chunks": [list(row) for row in chunks]})


def _rows_cached(
    encoder: Any,
    text: str,
    mode: str,
    cache: dict[str, np.ndarray[Any, Any]],
) -> tuple[int, int, np.ndarray[Any, Any], list[float]]:
    """Строки стороны из кэша кодировок: общий чанк кодируется один раз.

    Возвращает ``(chunk_count, content_count, rows, weights)``: первая и
    последняя строки — обрамление с весом 0, остальные — содержание с весом 1.
    """
    _, chunks, plan = plan_side(encoder, text, mode, limit=encoder.max_length)
    batch = cache.get(_chunk_key(chunks))
    if batch is None:
        batch = encoder.hidden_states(chunks)
        cache[_chunk_key(chunks)] = batch
    rows = np.stack([batch[chunk_index, row] for chunk_index, row in plan])
    weights = [0.0] + [1.0] * (len(plan) - 2) + [0.0]
    return len(chunks), len(plan) - 2, rows, weights


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise IntegrityError(f"corrupted {path.name}: {exc}") from exc
    if not isinstance(data, dict):
        raise IntegrityError(f"corrupted {path.name}: not a JSON object")
    return data


def _write_inputs(path: Path, inputs: Mapping[str, str]) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(dict(inputs), ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def _write_parquet(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = pa.schema(
        [
            ("pair_id", pa.string()),
            ("model", pa.string()),
            ("revision", pa.string()),
            ("layer", pa.int64()),
            ("mode", pa.string()),
            ("limit", pa.int64()),
            ("n_ref", pa.int64()),
            ("n_cand", pa.int64()),
            ("windows_ref", pa.int64()),
            ("windows_cand", pa.int64()),
            ("p", pa.float64()),
            ("r", pa.float64()),
            ("f1", pa.float64()),
            ("elapsed_ms", pa.float64()),
            ("peak_bytes", pa.int64()),
            ("status", pa.string()),
            ("reason", pa.string()),
        ]
    )
    tmp = path.with_suffix(".parquet.tmp")
    pq.write_table(pa.Table.from_pylist([dict(row) for row in rows], schema=schema), tmp)
    os.replace(tmp, path)


def _cell_key(pair_id: str, ref: ConfigRef) -> str:
    return f"{pair_id}|{ref.model_id}|{ref.revision}|{ref.layer}|{ref.mode}"


def _input_hash(
    pair_id: str, candidate_sha: str, reference_sha: str, ref: ConfigRef
) -> str:
    return canonical_sha256(
        {
            "pair_id": pair_id,
            "candidate_sha256": candidate_sha,
            "reference_sha256": reference_sha,
            "model": ref.model_id,
            "revision": ref.revision,
            "layer": ref.layer,
            "mode": ref.mode,
        }
    )


def run_score(
    pairs: Path,
    texts: Path,
    tasks: Path,
    run_root: Path,
    *,
    run_id: str,
    configs: Sequence[str],
    adapter_factory: AdapterFactory,
    scores_path: Path | None = None,
    block_rows: int | None = None,
    clock: Callable[[], float] | None = None,
) -> dict[str, int]:
    """Этап score: пары × конфигурации → ``scores.parquet`` + исключения + события."""
    events = EventLog(run_root, run_id=run_id, stage="score", clock=clock)
    events.event("start")
    ordered = sorted(
        {parse_config(text) for text in configs},
        key=lambda ref: (ref.model_id, ref.revision, ref.layer, ref.mode),
    )
    if not ordered:
        raise InvalidInputError("no scoring configurations (H10-D5a)")

    task_rows = read_table(tasks, TASK_FIELDS)
    pair_rows = read_table(pairs, PAIR_FIELDS, PAIR_OPTIONAL)
    text_rows = read_table(texts, TEXT_FIELDS)

    by_task: dict[str, dict[str, Any]] = {}
    for row in task_rows:
        key = str(row["task_id"])
        if key in by_task:
            raise IntegrityError(f"duplicate task_id {key!r} in {tasks}")
        by_task[key] = row
    seen_pairs: set[str] = set()
    unique_pairs: list[dict[str, Any]] = []
    for row in pair_rows:
        key = str(row["pair_id"])
        if key in seen_pairs:
            raise IntegrityError(f"duplicate pair_id {key!r} in {pairs}")
        seen_pairs.add(key)
        unique_pairs.append(row)
    by_text: dict[str, dict[str, Any]] = {}
    for row in text_rows:
        key = str(row["text_id"])
        if key in by_text:
            raise IntegrityError(f"duplicate text_id {key!r} in {texts}")
        by_text[key] = row

    scores_path = scores_path if scores_path is not None else run_root / "scores.parquet"
    existing: dict[str, dict[str, Any]] = {}
    if scores_path.exists():
        for row in read_table(scores_path, SCORE_FIELDS, SCORE_OPTIONAL):
            existing[_cell_key(str(row["pair_id"]), _config_from_row(row))] = row
    inputs_path = run_root / INPUTS_FILE
    inputs: dict[str, str] = _read_json_object(inputs_path) if inputs_path.exists() else {}

    exclusions: list[dict[str, Any]] = []
    if (run_root / "exclusions.jsonl").exists():
        for row in read_table(
            run_root / "exclusions.jsonl",
            ("event_id", "stage", "item_id", "reason", "detail"),
        ):
            exclusions.append(dict(row))
    seen_exclusions = {str(row["event_id"]) for row in exclusions}

    def exclude(item_id: str, reason: str, detail: str = "") -> None:
        event_id = _exclusion_id("score", item_id, reason, detail)
        if event_id not in seen_exclusions:
            seen_exclusions.add(event_id)
            exclusions.append(
                {
                    "event_id": event_id,
                    "stage": "score",
                    "item_id": item_id,
                    "reason": reason,
                    "detail": detail,
                }
            )

    counts = {"rows_in": 0, "rows_ok": 0, "rows_excluded": 0, "rows_failed": 0, "rows_pending": 0}
    rows_out: list[dict[str, Any]] = []
    new_inputs: dict[str, str] = {}
    handles: dict[str, Any] = {}
    broken: dict[str, str] = {}
    cache: dict[tuple[str, int], dict[str, np.ndarray[Any, Any]]] = {}
    total = len(unique_pairs)
    for index, pair in enumerate(sorted(unique_pairs, key=lambda row: str(row["pair_id"])), 1):
        pair_id = str(pair["pair_id"])
        task = by_task.get(str(pair["task_id"]))
        if task is None:
            raise IntegrityError(f"pair {pair_id!r} references unknown task {pair['task_id']!r}")
        language = str(task["language"])
        if language not in ("en", "ru"):
            raise InvalidInputError(f"task {task['task_id']!r}: language must be en or ru")
        applied = [ref for ref in ordered if applicable(ref, language)]
        if not applied:
            raise InvalidInputError(
                f"pair {pair_id!r}: no scoring configuration applies to {language!r}"
            )
        counts["rows_in"] += len(applied)
        candidate = by_text.get(str(pair["candidate_id"]))
        reference = by_text.get(str(task["reference_id"]))
        reason: str | None = None
        if pair["status"] != "ok":
            reason = "pair_status"
        elif candidate is None or reference is None:
            reason = "missing_text"
        elif not str(candidate["text"]).strip() or not str(reference["text"]).strip():
            reason = "empty_side"
        elif (
            str(candidate["language"]) != language
            or str(reference["language"]) != language
        ):
            reason = "language_mismatch"
        if reason is not None:
            exclude(pair_id, reason)
            counts["rows_excluded"] += len(applied)
            for ref in applied:
                rows_out.append(_excluded_row(pair_id, ref, reason))
            events.event("item", item_id=pair_id, done=index, total=total, cells=len(applied))
            continue

        assert candidate is not None and reference is not None  # сужено проверкой выше
        candidate_text = str(candidate["text"])
        reference_text = str(reference["text"])
        for ref in applied:
            key = _cell_key(pair_id, ref)
            input_hash = _input_hash(
                pair_id, str(candidate["sha256"]), str(reference["sha256"]), ref
            )
            new_inputs[key] = input_hash
            old = existing.get(key)
            if (
                old is not None
                and old.get("status") in ("ok", "overflow")
                and inputs.get(key) == input_hash
            ):
                rows_out.append(dict(old))
                counts["rows_ok"] += 1
                continue
            rows_out.append(
                _score_cell(
                    pair_id,
                    ref,
                    candidate_text,
                    reference_text,
                    adapter_factory,
                    handles,
                    broken,
                    cache,
                    block_rows,
                )
            )
            if rows_out[-1]["status"] == "ok":
                counts["rows_ok"] += 1
            elif rows_out[-1]["status"] == "failed":
                counts["rows_failed"] += 1
                exclude(
                    f"{pair_id}:{ref.key}:{ref.layer}:{ref.mode}",
                    rows_out[-1]["reason"],
                )
            else:  # overflow — записанный исход, не исключение
                counts["rows_ok"] += 1
        events.event("item", item_id=pair_id, done=index, total=total, cells=len(applied))

    rows_out.sort(key=lambda row: (row["pair_id"], row["model"], row["layer"], row["mode"]))
    _write_parquet(scores_path, rows_out)
    _write_inputs(inputs_path, new_inputs)
    if exclusions:
        from itersum.evaluation.h10.stages import _write_rows

        _write_rows(run_root / "exclusions.jsonl", exclusions)
    events.event(
        "completion",
        rows_in=counts["rows_in"],
        rows_ok=counts["rows_ok"],
        rows_excluded=counts["rows_excluded"],
        rows_failed=counts["rows_failed"],
        rows_pending=counts["rows_pending"],
    )
    return counts


def _config_from_row(row: Mapping[str, Any]) -> ConfigRef:
    spec = MODEL_BY_ID.get(row["model"]) if isinstance(row.get("model"), str) else None
    if spec is None:
        raise IntegrityError(f"unknown score model {row.get('model')!r}")
    return parse_config(f"{spec.key}:{int(row['layer'])}:{row['mode']}")


def _excluded_row(pair_id: str, ref: ConfigRef, reason: str) -> dict[str, Any]:
    return {
        "pair_id": pair_id,
        "model": ref.model_id,
        "revision": ref.revision,
        "layer": ref.layer,
        "mode": ref.mode,
        "limit": MODELS[ref.key].limit,
        "n_ref": None,
        "n_cand": None,
        "windows_ref": None,
        "windows_cand": None,
        "p": None,
        "r": None,
        "f1": None,
        "elapsed_ms": None,
        "peak_bytes": None,
        "status": "excluded",
        "reason": reason,
    }


def _score_cell(
    pair_id: str,
    ref: ConfigRef,
    candidate_text: str,
    reference_text: str,
    adapter_factory: AdapterFactory,
    handles: dict[str, Any],
    broken: dict[str, str],
    cache: dict[tuple[str, int], dict[str, np.ndarray[Any, Any]]],
    block_rows: int | None,
) -> dict[str, Any]:
    started = time.perf_counter()
    row: dict[str, Any] = {
        "pair_id": pair_id,
        "model": ref.model_id,
        "revision": ref.revision,
        "layer": ref.layer,
        "mode": ref.mode,
        "limit": MODELS[ref.key].limit,
        "n_ref": None,
        "n_cand": None,
        "windows_ref": None,
        "windows_cand": None,
        "p": None,
        "r": None,
        "f1": None,
        "elapsed_ms": None,
        "peak_bytes": None,
        "status": "ok",
        "reason": None,
    }
    if ref.key in broken:
        row["status"] = "failed"
        row["reason"] = broken[ref.key]
        row["elapsed_ms"] = (time.perf_counter() - started) * 1000.0
        return row
    try:
        handle = handles.get(ref.key)
        if handle is None:
            try:
                handle = adapter_factory.handle(ref.key)
                handles[ref.key] = handle
            except Exception as exc:
                broken[ref.key] = f"adapter_error: {exc!r}"[:_REASON_LIMIT]
                row["status"] = "failed"
                row["reason"] = broken[ref.key]
                row["elapsed_ms"] = (time.perf_counter() - started) * 1000.0
                return row
        encoder = handle.encoder(ref.layer)
        specials = int(encoder.special_token_count)
        row["n_ref"] = len(encoder.tokenize(reference_text)) + int(specials)
        row["n_cand"] = len(encoder.tokenize(candidate_text)) + int(specials)
        cell_cache = cache.setdefault((ref.key, ref.layer), {})
        ref_windows, _, ref_rows, ref_weights = _rows_cached(
            encoder, reference_text, ref.mode, cell_cache
        )
        cand_windows, _, cand_rows, cand_weights = _rows_cached(
            encoder, candidate_text, ref.mode, cell_cache
        )
        row["windows_ref"] = ref_windows
        row["windows_cand"] = cand_windows
        p, r, f1 = greedy_f1(
            cand_rows,
            ref_rows,
            cand_weights,
            ref_weights,
            block_rows=block_rows,
        )
        if not (np.isfinite(p) and np.isfinite(r) and np.isfinite(f1)):
            row["status"] = "failed"
            row["reason"] = "nonfinite"
            row["p"] = row["r"] = row["f1"] = None
        else:
            row["p"] = float(p)
            row["r"] = float(r)
            row["f1"] = float(f1)
        row["peak_bytes"] = encoder.last_peak_bytes
    except SideOverflowError:
        row["status"] = "overflow"
    except EmptySideError:
        row["status"] = "excluded"
        row["reason"] = "empty_side"
    except Exception as exc:
        row["status"] = "failed"
        row["reason"] = f"adapter_error: {exc!r}"[:_REASON_LIMIT]
    row["elapsed_ms"] = (time.perf_counter() - started) * 1000.0
    return row
