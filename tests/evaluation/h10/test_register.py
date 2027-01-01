"""H10-D6a milestone 4: D4a register builders (register).

Офлайн-тесты: разбор MTRAG ``reference.jsonl`` (ANSWERABLE, один эталон,
непустые свидетельства, instruction из последней реплики), права «по умолчанию
запрещено», существование локаторов и прохождение выпущенных строк через
настоящий этап ``sources`` (хеши и исключение ``use_ok=false``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from itersum.evaluation.h10.errors import InvalidInputError


def mtrag_row(
    task_id: str,
    *,
    answerability: Any = None,
    targets: Any = None,
    contexts: Any = None,
    dialogue: Any = None,
) -> dict[str, Any]:
    if answerability is None:
        answerability = ["ANSWERABLE"]
    if targets is None:
        targets = [{"text": "Reference answer."}]
    if contexts is None:
        contexts = [{"document_id": "d1", "text": "Evidence passage."}]
    if dialogue is None:
        dialogue = [
            {"speaker": "USER", "text": "First question."},
            {"speaker": "USER", "text": "The final question?"},
        ]
    return {
        "task_id": task_id,
        "input": dialogue,
        "contexts": contexts,
        "targets": targets,
        "answerability": answerability,
    }


def write_source(tmp_path: Path, rows: list[dict[str, Any]]) -> Path:
    path = tmp_path / "reference.jsonl"
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


def extract(
    tmp_path: Path, rows: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    from itersum.evaluation.h10.register import extract_mtrag

    return extract_mtrag(
        write_source(tmp_path, rows),
        tmp_path / "extracted",
        revision="e0970de1",
        reviewer="lead",
        review_ref="r1",
        retrieved_utc="2027-01-01T00:00:00Z",
    )


def test_mtrag_eligible_rows_built_with_deny_defaults(tmp_path: Path) -> None:
    rows, skipped = extract(tmp_path, [mtrag_row("t1")])
    assert skipped == {}
    assert len(rows) == 1
    row = rows[0]
    assert row["dataset"] == "mtrag"
    assert row["revision"] == "e0970de1"
    assert row["language"] == "en"
    assert row["use_ok"] is False
    assert row["send_ok"] is False
    assert row["redistribute_ok"] is False
    assert Path(row["locator"]).exists()
    extraction = json.loads(Path(row["locator"]).read_text(encoding="utf-8"))
    assert extraction["instruction"] == "The final question?"
    assert extraction["contexts"][0]["text"] == "Evidence passage."


def test_mtrag_filters_ineligible_rows(tmp_path: Path) -> None:
    rows, skipped = extract(
        tmp_path,
        [
            mtrag_row("t1"),
            mtrag_row("t2", answerability=["UNANSWERABLE"]),
            mtrag_row("t3", targets=[]),
            mtrag_row("t4", contexts=[]),
        ],
    )
    assert [row["locator"] for row in rows]
    assert len(rows) == 1
    assert skipped == {
        "not_answerable": 1,
        "not_single_target": 1,
        "no_evidence": 1,
    }


def test_mtrag_rejects_invalid_json(tmp_path: Path) -> None:
    path = write_source(tmp_path, [mtrag_row("t1")])
    path.write_text('{"broken": ', encoding="utf-8")
    with pytest.raises(InvalidInputError, match="invalid JSON"):
        from itersum.evaluation.h10.register import extract_mtrag

        extract_mtrag(
            path,
            tmp_path / "extracted",
            revision="r",
            reviewer="lead",
            review_ref="r1",
            retrieved_utc="2027-01-01T00:00:00Z",
        )


def test_register_rows_pass_sources_stage(tmp_path: Path) -> None:
    rows, _ = extract(tmp_path, [mtrag_row("t1"), mtrag_row("t2")])
    from itersum.evaluation.h10.register import write_register
    from itersum.evaluation.h10.stages import run_sources

    register_path = tmp_path / "register.jsonl"
    write_register(register_path, rows)
    summary = run_sources(register_path, tmp_path, run_id="r1")
    assert summary["rows_in"] == 2
    assert summary["rows_ok"] == 0  # use_ok=false → исключены с причиной
    assert summary["rows_excluded"] == 2
    assert not (tmp_path / "sources.jsonl").exists()
    exclusions = [
        json.loads(line)
        for line in (tmp_path / "exclusions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(exclusions) == 2
    assert all("use not permitted" in row["reason"] for row in exclusions)


def test_register_row_rejects_missing_field(tmp_path: Path) -> None:
    from itersum.evaluation.h10.register import register_row

    with pytest.raises(InvalidInputError):
        register_row(dataset="d", revision="r", locator="l", language="en",
                     license="CC", attribution="a", reviewer="r", review_ref="r1",
                     retrieved_utc="")


def test_mtrag_duplicate_ids_skipped(tmp_path: Path) -> None:
    rows, skipped = extract(tmp_path, [mtrag_row("t1"), mtrag_row("t1")])
    assert len(rows) == 1
    assert skipped == {"duplicate_id": 1}


def test_mtrag_missing_dialogue_skipped(tmp_path: Path) -> None:
    rows, skipped = extract(tmp_path, [mtrag_row("t1", dialogue=[])])
    assert rows == []
    assert skipped == {"no_dialogue": 1}


def test_mtrag_empty_last_question_skipped(tmp_path: Path) -> None:
    rows, skipped = extract(
        tmp_path, [mtrag_row("t1", dialogue=[{"speaker": "USER", "text": "   "}])]
    )
    assert rows == []
    assert skipped == {"no_question": 1}


def test_mtrag_non_dict_last_turn_skipped(tmp_path: Path) -> None:
    rows, skipped = extract(tmp_path, [mtrag_row("t1", dialogue=["plain string"])])
    assert rows == []
    assert skipped == {"no_question": 1}


def test_register_row_carries_optional_fields(tmp_path: Path) -> None:
    from itersum.evaluation.h10.register import register_row

    row = register_row(
        dataset="wiki",
        revision="r",
        locator="unused",
        language="ru",
        license="CC",
        attribution="a",
        reviewer="lead",
        review_ref="r1",
        retrieved_utc="2027-01-01T00:00:00Z",
        qid="Q1",
        page_id="p1",
        topic_id="t1",
    )
    assert row["qid"] == "Q1"
    assert row["page_id"] == "p1"
    assert row["topic_id"] == "t1"
    assert row["use_ok"] is False


def test_mtrag_two_targets_skipped(tmp_path: Path) -> None:
    rows, skipped = extract(
        tmp_path, [mtrag_row("t1", targets=[{"text": "a"}, {"text": "b"}])]
    )
    assert rows == []
    assert skipped == {"not_single_target": 1}


def test_mtrag_excludes_h9_conversations(tmp_path: Path) -> None:
    from itersum.evaluation.h10.register import extract_mtrag

    h9 = tmp_path / "mtrag_tasks.csv"
    h9.write_text(
        "doc_id,split,answerability\n"
        "conv1<::>2,holdout,ANSWERABLE\n"
        "other<::>1,holdout,ANSWERABLE\n",
        encoding="utf-8",
    )
    rows, skipped = extract_mtrag(
        write_source(
            tmp_path,
            [mtrag_row("conv1<::>2"), mtrag_row("conv1<::>3"), mtrag_row("conv2<::>1")],
        ),
        tmp_path / "extracted",
        revision="r",
        reviewer="lead",
        review_ref="r1",
        retrieved_utc="2027-01-01T00:00:00Z",
        exclude_h9=h9,
    )
    assert len(rows) == 1  # диалог conv1 исключён целиком
    assert skipped == {"h9_excluded": 2}
