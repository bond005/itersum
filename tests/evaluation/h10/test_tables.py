"""H10-D6a: table readers and the selection-matrix joins."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from tests.evaluation.h10.conftest import (
    select_tables,
    valid_manifest,
    write_jsonl,
    write_manifest,
)

from itersum.evaluation.h10.errors import IntegrityError, InvalidInputError
from itersum.evaluation.h10.pipeline import select_manifest
from itersum.evaluation.h10.tables import PAIR_FIELDS, PAIR_OPTIONAL, read_table


def rewrite(tmp: Path, name: str, rows: list[dict[str, Any]]) -> None:
    write_jsonl(tmp, name, rows)


def load_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_read_table_missing_file(tmp_path: Path) -> None:
    with pytest.raises(InvalidInputError, match="missing table"):
        read_table(tmp_path / "absent.jsonl", ("a",))


def test_read_table_invalid_json_line(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text("not json\n", encoding="utf-8")
    with pytest.raises(InvalidInputError, match="invalid JSON"):
        read_table(path, ("a",))


def test_read_table_unknown_field(tmp_path: Path) -> None:
    row = {
        "pair_id": "p1",
        "task_id": "t1",
        "candidate_id": "c1",
        "origin": "qwen",
        "variant": "core",
        "bin_ref": "long",
        "bin_cand": "long",
        "status": "ok",
        "zzz": 1,
    }
    path = write_jsonl(tmp_path, "pairs", [row])
    with pytest.raises(InvalidInputError, match="unknown fields"):
        read_table(path, PAIR_FIELDS, PAIR_OPTIONAL)


def test_read_table_missing_field(tmp_path: Path) -> None:
    path = write_jsonl(tmp_path, "pairs", [{"pair_id": "p1"}])
    with pytest.raises(InvalidInputError, match="missing fields"):
        read_table(path, PAIR_FIELDS, PAIR_OPTIONAL)


def test_read_table_unsupported_suffix(tmp_path: Path) -> None:
    path = tmp_path / "scores.csv"
    path.write_text("x", encoding="utf-8")
    with pytest.raises(InvalidInputError, match="unsupported"):
        read_table(path, ("a",))


def test_read_table_row_not_an_object(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text("1\n\n   \n", encoding="utf-8")  # не объект + пустые строки пропускаются
    with pytest.raises(InvalidInputError, match="not a JSON object"):
        read_table(path, ("a",))


def test_read_table_unreadable(tmp_path: Path) -> None:
    path = tmp_path / "dir.jsonl"
    path.mkdir()
    with pytest.raises(InvalidInputError, match="cannot read table"):
        read_table(path, ("a",))


def test_read_table_parquet(tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = tmp_path / "scores.parquet"
    pq.write_table(
        pa.table({"pair_id": ["p1"], "status": ["ok"]}),
        path,
    )
    assert read_table(path, ("pair_id", "status")) == [{"pair_id": "p1", "status": "ok"}]


def test_select_manifest_without_artifacts(tmp_path: Path) -> None:
    manifest = valid_manifest()
    del manifest["artifacts"]
    with pytest.raises(InvalidInputError, match="artifacts"):
        select_manifest(write_manifest(tmp_path, manifest), "en", "grounded_qa", "long")
    manifest = valid_manifest()
    manifest["artifacts"] = []
    with pytest.raises(InvalidInputError, match="artifact"):
        select_manifest(write_manifest(tmp_path, manifest), "en", "grounded_qa", "long")


def test_select_manifest_multiple_artifacts(tmp_path: Path) -> None:
    _, path = select_tables(tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["artifacts"].append({"path": "tasks", "type": "tasks", "stage": "split"})
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(InvalidInputError, match="multiple"):
        select_manifest(path, "en", "grounded_qa", "long")


def test_select_manifest_unknown_score_model(tmp_path: Path) -> None:
    _, path = select_tables(tmp_path)
    rows = load_rows(tmp_path / "scores")
    rows[0]["model"] = "unknown/model"
    rewrite(tmp_path, "scores", rows)
    with pytest.raises(InvalidInputError, match="unknown score model"):
        select_manifest(path, "en", "grounded_qa", "long")


def test_select_manifest_revision_mismatch(tmp_path: Path) -> None:
    _, path = select_tables(tmp_path)
    rows = load_rows(tmp_path / "scores")
    rows[0]["revision"] = "00" * 32
    rewrite(tmp_path, "scores", rows)
    with pytest.raises(InvalidInputError, match="revision mismatch"):
        select_manifest(path, "en", "grounded_qa", "long")


def test_select_manifest_invalid_layer(tmp_path: Path) -> None:
    _, path = select_tables(tmp_path)
    rows = load_rows(tmp_path / "scores")
    rows[0]["layer"] = 99
    rewrite(tmp_path, "scores", rows)
    with pytest.raises(InvalidInputError, match="outside"):
        select_manifest(path, "en", "grounded_qa", "long")
    rows[0]["layer"] = "8"
    rewrite(tmp_path, "scores", rows)
    with pytest.raises(InvalidInputError, match="invalid layer"):
        select_manifest(path, "en", "grounded_qa", "long")


def test_select_manifest_invalid_mode_and_f1(tmp_path: Path) -> None:
    _, path = select_tables(tmp_path)
    rows = load_rows(tmp_path / "scores")
    rows[2]["mode"] = "prefix"  # mnli — прежняя модель, только window
    rewrite(tmp_path, "scores", rows)
    with pytest.raises(InvalidInputError, match="mode"):
        select_manifest(path, "en", "grounded_qa", "long")
    rows = load_rows(tmp_path / "scores")
    rows[0]["f1"] = "0.5"
    rewrite(tmp_path, "scores", rows)
    with pytest.raises(InvalidInputError, match="invalid f1"):
        select_manifest(path, "en", "grounded_qa", "long")


def test_select_manifest_excluded_pairs_counted(tmp_path: Path) -> None:
    _, path = select_tables(tmp_path)
    rows = load_rows(tmp_path / "pairs")
    rows.append(
        {
            "pair_id": "p3",
            "task_id": "t1",
            "candidate_id": "c1",
            "origin": "qwen",
            "variant": "core",
            "bin_ref": "long",
            "bin_cand": "long",
            "status": "failed",
            "reason": "truncated",
        }
    )
    rewrite(tmp_path, "pairs", rows)
    result = select_manifest(path, "en", "grounded_qa", "long")
    assert result["n_pairs"] == 2
    assert result["exclusions"] == 1
    assert result["modern"] == "gte:8:full"


def test_select_manifest_validation_rows_ignored(tmp_path: Path) -> None:
    _, path = select_tables(tmp_path)
    tasks = load_rows(tmp_path / "tasks")
    tasks.append(dict(tasks[0], task_id="t3", split="validation", reference_id="r3"))
    rewrite(tmp_path, "tasks", tasks)
    pairs = load_rows(tmp_path / "pairs")
    pairs.append(dict(pairs[0], pair_id="p3", task_id="t3", status="ok"))
    rewrite(tmp_path, "pairs", pairs)
    texts = load_rows(tmp_path / "texts")
    texts.append(dict(texts[0], text_id="r3"))
    rewrite(tmp_path, "texts", texts)
    scores = load_rows(tmp_path / "scores")
    scores.append(dict(scores[0], pair_id="p3"))
    rewrite(tmp_path, "scores", scores)
    result = select_manifest(path, "en", "grounded_qa", "long")
    assert result["n_pairs"] == 2
    assert result["n_groups"] == 1
    # Строки валидации не входят в матрицу: хеш входа совпадает с хешем без них.
    (tmp_path / "clean").mkdir()
    _, clean_path = select_tables(tmp_path / "clean")
    assert result["input_sha256"] == select_manifest(
        clean_path, "en", "grounded_qa", "long"
    )["input_sha256"]


def test_select_manifest_validation_task_without_reference_text(tmp_path: Path) -> None:
    # Проверка эталона применяется только к development: задание на валидации
    # без текста эталона не должно останавливать подбор (контракт соединения).
    _, path = select_tables(tmp_path)
    tasks = load_rows(tmp_path / "tasks")
    tasks.append(dict(tasks[0], task_id="t3", split="validation", reference_id="r3"))
    rewrite(tmp_path, "tasks", tasks)
    pairs = load_rows(tmp_path / "pairs")
    pairs.append(dict(pairs[0], pair_id="p3", task_id="t3", status="ok"))
    rewrite(tmp_path, "pairs", pairs)
    result = select_manifest(path, "en", "grounded_qa", "long")
    assert result["n_pairs"] == 2


def test_build_selection_input_rejects_bad_artifact_entry(tmp_path: Path) -> None:
    # Прямой вызов обходит валидацию манифеста: защита остаётся обязательной.
    from itersum.evaluation.h10.tables import build_selection_input

    with pytest.raises(InvalidInputError, match="artifact entry"):
        build_selection_input(
            {"artifacts": [1]}, tmp_path, "en", "grounded_qa", "long"
        )


def test_select_manifest_duplicate_pair_id(tmp_path: Path) -> None:
    _, path = select_tables(tmp_path)
    pairs = load_rows(tmp_path / "pairs")
    pairs.append(dict(pairs[0]))
    rewrite(tmp_path, "pairs", pairs)
    with pytest.raises(IntegrityError, match="duplicate pair_id"):
        select_manifest(path, "en", "grounded_qa", "long")


def test_select_manifest_duplicate_label_id(tmp_path: Path) -> None:
    _, path = select_tables(tmp_path)
    labels = load_rows(tmp_path / "labels")
    labels.append(dict(labels[0]))
    rewrite(tmp_path, "labels", labels)
    with pytest.raises(IntegrityError, match="duplicate label"):
        select_manifest(path, "en", "grounded_qa", "long")


def test_select_manifest_missing_label(tmp_path: Path) -> None:
    _, path = select_tables(tmp_path)
    rewrite(tmp_path, "labels", load_rows(tmp_path / "labels")[:1])
    with pytest.raises(InvalidInputError, match="missing usable label"):
        select_manifest(path, "en", "grounded_qa", "long")


def test_select_manifest_invalid_quality(tmp_path: Path) -> None:
    _, path = select_tables(tmp_path)
    labels = load_rows(tmp_path / "labels")
    labels[0]["quality"] = 1.5
    rewrite(tmp_path, "labels", labels)
    with pytest.raises(InvalidInputError, match="invalid quality"):
        select_manifest(path, "en", "grounded_qa", "long")


def test_select_manifest_duplicate_text_id(tmp_path: Path) -> None:
    _, path = select_tables(tmp_path)
    texts = load_rows(tmp_path / "texts")
    texts.append(dict(texts[0]))
    rewrite(tmp_path, "texts", texts)
    with pytest.raises(IntegrityError, match="duplicate text_id"):
        select_manifest(path, "en", "grounded_qa", "long")


def test_select_manifest_missing_candidate_text(tmp_path: Path) -> None:
    _, path = select_tables(tmp_path)
    texts = [t for t in load_rows(tmp_path / "texts") if t["text_id"] != "c1"]
    rewrite(tmp_path, "texts", texts)
    with pytest.raises(InvalidInputError, match="candidate text missing"):
        select_manifest(path, "en", "grounded_qa", "long")


def test_select_manifest_missing_reference_text(tmp_path: Path) -> None:
    _, path = select_tables(tmp_path)
    texts = [t for t in load_rows(tmp_path / "texts") if t["text_id"] != "r1"]
    rewrite(tmp_path, "texts", texts)
    with pytest.raises(InvalidInputError, match="reference text missing"):
        select_manifest(path, "en", "grounded_qa", "long")


def test_select_manifest_no_tasks_for_cell(tmp_path: Path) -> None:
    _, path = select_tables(tmp_path)
    with pytest.raises(InvalidInputError, match="no tasks"):
        select_manifest(path, "ru", "grounded_qa", "long")


def test_select_manifest_no_eligible_score_rows(tmp_path: Path) -> None:
    _, path = select_tables(tmp_path)
    rows = load_rows(tmp_path / "scores")
    for row in rows:
        row["status"] = "failed"
    rewrite(tmp_path, "scores", rows)
    with pytest.raises(InvalidInputError, match="no eligible score rows"):
        select_manifest(path, "en", "grounded_qa", "long")


def test_select_manifest_failed_score_rows_skipped(tmp_path: Path) -> None:
    _, path = select_tables(tmp_path)
    rows = load_rows(tmp_path / "scores")
    rows.append(dict(rows[0], status="failed"))
    rewrite(tmp_path, "scores", rows)
    assert select_manifest(path, "en", "grounded_qa", "long")["modern"] == "gte:8:full"


def test_select_manifest_calibration_unreadable(tmp_path: Path) -> None:
    _, path = select_tables(tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["artifacts"].append({"path": "calibration", "type": "calibration", "stage": "score"})
    path.write_text(json.dumps(data), encoding="utf-8")
    (tmp_path / "calibration").mkdir()
    with pytest.raises(InvalidInputError, match="cannot read calibration"):
        select_manifest(path, "en", "grounded_qa", "long")


def test_select_manifest_calibration_ok_and_errors(tmp_path: Path) -> None:
    _, path = select_tables(tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["artifacts"].append({"path": "calibration", "type": "calibration", "stage": "score"})
    path.write_text(json.dumps(data), encoding="utf-8")
    (tmp_path / "calibration").write_text(
        json.dumps({"mnli:19:window": {"p95_latency_ms": 12.5, "peak_bytes": 1000}}),
        encoding="utf-8",
    )
    assert select_manifest(path, "en", "grounded_qa", "long")["modern"] == "gte:8:full"

    (tmp_path / "calibration").write_text("[1]", encoding="utf-8")
    with pytest.raises(InvalidInputError, match="not a JSON object"):
        select_manifest(path, "en", "grounded_qa", "long")

    (tmp_path / "calibration").write_text(
        json.dumps({"mnli:19:window": {"p95_latency_ms": "slow"}}), encoding="utf-8"
    )
    with pytest.raises(InvalidInputError, match="p95_latency_ms"):
        select_manifest(path, "en", "grounded_qa", "long")

    (tmp_path / "calibration").write_text(
        json.dumps({"mnli:19:window": {"peak_bytes": "big"}}), encoding="utf-8"
    )
    with pytest.raises(InvalidInputError, match="peak_bytes"):
        select_manifest(path, "en", "grounded_qa", "long")

    (tmp_path / "calibration").write_text(json.dumps({"mnli:19:window": [1]}), encoding="utf-8")
    with pytest.raises(InvalidInputError, match="calibration entry"):
        select_manifest(path, "en", "grounded_qa", "long")

    data["artifacts"].append({"path": "calibration", "type": "calibration", "stage": "score"})
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(InvalidInputError, match="multiple"):
        select_manifest(path, "en", "grounded_qa", "long")
