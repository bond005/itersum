"""H10-D6a milestone 2: защитные ветки этапов (покрытие вехи 2)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from itersum.evaluation.h10.errors import IntegrityError, InvalidInputError
from itersum.evaluation.h10.stages import (
    _parse_translation_output,
    _read_rows,
    _split_paragraphs,
    run_compare,
    run_generate,
    run_review,
    run_split,
)


def test_read_rows_missing_table(tmp_path: Path) -> None:
    with pytest.raises(InvalidInputError):
        _read_rows(tmp_path / "absent.jsonl", ("x",), ())


def test_read_rows_invalid_json(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text("{not json\n", encoding="utf-8")
    with pytest.raises(InvalidInputError):
        _read_rows(path, ("x",), ())


def test_read_rows_non_object_row(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text('["list row"]\n', encoding="utf-8")
    with pytest.raises(InvalidInputError):
        _read_rows(path, ("x",), ())


def test_split_rejects_unknown_phase(tmp_path: Path) -> None:
    sources = tmp_path / "sources.jsonl"
    sources.write_text("", encoding="utf-8")
    with pytest.raises(InvalidInputError):
        run_split(sources, tmp_path, run_id="r1", phase="smoke")


def test_split_rejects_duplicate_source_id(tmp_path: Path) -> None:
    row = {
        "source_id": "s1",
        "dataset": "wiki",
        "revision": "r1",
        "locator": "unused",
        "retrieved_utc": "2027-01-01T00:00:00Z",
        "language": "ru",
        "license": "CC",
        "attribution": "a",
        "use_ok": True,
        "send_ok": True,
        "redistribute_ok": True,
        "reviewer": "r",
        "review_ref": "r1",
        "raw_sha256": "0" * 64,
        "clean_sha256": "0" * 64,
    }
    rows = [row, dict(row)]
    path = tmp_path / "sources.jsonl"
    path.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in rows),
        encoding="utf-8",
    )
    with pytest.raises(InvalidInputError):
        run_split(path, tmp_path, run_id="r1")


def test_split_rejects_unknown_parent(tmp_path: Path) -> None:
    rows = [
        {
            "source_id": "s1",
            "dataset": "wiki",
            "revision": "r1",
            "locator": str(tmp_path / "s1.txt"),
            "retrieved_utc": "2027-01-01T00:00:00Z",
            "language": "ru",
            "license": "CC",
            "attribution": "a",
            "use_ok": True,
            "send_ok": True,
            "redistribute_ok": True,
            "reviewer": "r",
            "review_ref": "r1",
            "raw_sha256": "0" * 64,
            "clean_sha256": "0" * 64,
            "parent_ids": ["absent"],
        }
    ]
    (tmp_path / "s1.txt").write_text("alpha", encoding="utf-8")
    path = tmp_path / "sources.jsonl"
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    with pytest.raises(InvalidInputError):
        run_split(path, tmp_path, run_id="r1")


def test_split_rejects_bad_parent_ids_type(tmp_path: Path) -> None:
    rows = [
        {
            "source_id": "s1",
            "dataset": "wiki",
            "revision": "r1",
            "locator": str(tmp_path / "s1.txt"),
            "retrieved_utc": "2027-01-01T00:00:00Z",
            "language": "ru",
            "license": "CC",
            "attribution": "a",
            "use_ok": True,
            "send_ok": True,
            "redistribute_ok": True,
            "reviewer": "r",
            "review_ref": "r1",
            "raw_sha256": "0" * 64,
            "clean_sha256": "0" * 64,
            "parent_ids": "s0",
        }
    ]
    (tmp_path / "s1.txt").write_text("alpha", encoding="utf-8")
    path = tmp_path / "sources.jsonl"
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    with pytest.raises(InvalidInputError):
        run_split(path, tmp_path, run_id="r1")


def test_generate_rejects_duplicate_tasks(tmp_path: Path) -> None:
    rows = [
        {
            "task_id": "t1",
            "track": "A",
            "task": "grounded_qa",
            "language": "en",
            "domain": "d",
            "topic_id": "top1",
            "group_id": "g1",
            "split": "development",
            "instruction": "Q",
            "evidence_ids": [],
            "reference_id": "r1",
            "target_bin": "1-512",
            "provenance": "expert",
            "reserved": False,
        },
        dict(
            {
                "task_id": "t1",
                "track": "A",
                "task": "grounded_qa",
                "language": "en",
                "domain": "d",
                "topic_id": "top1",
                "group_id": "g1",
                "split": "development",
                "instruction": "Q",
                "evidence_ids": [],
                "reference_id": "r1",
                "target_bin": "1-512",
                "provenance": "expert",
                "reserved": False,
            }
        ),
    ]
    path = tmp_path / "tasks.jsonl"
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    with pytest.raises(InvalidInputError):
        run_generate(
            path,
            tmp_path / "texts.jsonl",
            tmp_path,
            run_id="r1",
            providers={},
            prompts={},
            tokenizer=len,
            output_budgets={},
            budget=None,
        )


def test_generate_rejects_duplicate_text_ids(tmp_path: Path) -> None:
    from itersum.evaluation.h10.providers import FakeProvider

    tasks_path = tmp_path / "tasks.jsonl"
    tasks_path.write_text("", encoding="utf-8")
    rows = [
        {
            "text_id": "r1",
            "source_ids": [],
            "language": "en",
            "role": "reference",
            "text": "x",
            "sha256": "0" * 64,
            "sections": [],
            "lengths": {},
        },
        dict(
            {
                "text_id": "r1",
                "source_ids": [],
                "language": "en",
                "role": "reference",
                "text": "y",
                "sha256": "0" * 64,
                "sections": [],
                "lengths": {},
            }
        ),
    ]
    texts_path = tmp_path / "texts.jsonl"
    texts_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    with pytest.raises(IntegrityError):
        run_generate(
            tasks_path,
            texts_path,
            tmp_path,
            run_id="r1",
            providers={"qwen": FakeProvider(role="generator", family="qwen")},
            prompts={"generator": {"en": "S"}},
            tokenizer=len,
            output_budgets={"1-512": 1024},
            budget=None,
        )


def test_generate_rejects_provider_without_spec(tmp_path: Path) -> None:
    tasks = [
        {
            "task_id": "t1",
            "track": "A",
            "task": "grounded_qa",
            "language": "en",
            "domain": "d",
            "topic_id": "top1",
            "group_id": "g1",
            "split": "development",
            "instruction": "Q",
            "evidence_ids": [],
            "reference_id": "r1",
            "target_bin": "1-512",
            "provenance": "expert",
            "reserved": False,
        }
    ]
    texts = [
        {
            "text_id": "r1",
            "source_ids": [],
            "language": "en",
            "role": "reference",
            "text": "x",
            "sha256": "0" * 64,
            "sections": [],
            "lengths": {},
        }
    ]
    tasks_path = tmp_path / "tasks.jsonl"
    tasks_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in tasks),
        encoding="utf-8",
    )
    texts_path = tmp_path / "texts.jsonl"
    texts_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in texts),
        encoding="utf-8",
    )
    with pytest.raises(InvalidInputError):
        run_generate(
            tasks_path,
            texts_path,
            tmp_path,
            run_id="r1",
            providers={"qwen": object()},
            prompts={"generator": {"en": "S"}},
            tokenizer=len,
            output_budgets={"1-512": 1024},
            budget=None,
        )


def test_generate_rejects_missing_output_budget(tmp_path: Path) -> None:
    from itersum.evaluation.h10.providers import FakeProvider

    tasks = [
        {
            "task_id": "t1",
            "track": "A",
            "task": "grounded_qa",
            "language": "en",
            "domain": "d",
            "topic_id": "top1",
            "group_id": "g1",
            "split": "development",
            "instruction": "Q",
            "evidence_ids": [],
            "reference_id": "r1",
            "target_bin": "1-512",
            "provenance": "expert",
            "reserved": False,
        }
    ]
    texts = [
        {
            "text_id": "r1",
            "source_ids": [],
            "language": "en",
            "role": "reference",
            "text": "x",
            "sha256": "0" * 64,
            "sections": [],
            "lengths": {},
        }
    ]
    tasks_path = tmp_path / "tasks.jsonl"
    tasks_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in tasks),
        encoding="utf-8",
    )
    texts_path = tmp_path / "texts.jsonl"
    texts_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in texts),
        encoding="utf-8",
    )
    with pytest.raises(InvalidInputError):
        run_generate(
            tasks_path,
            texts_path,
            tmp_path,
            run_id="r1",
            providers={"qwen": FakeProvider(role="generator", family="qwen")},
            prompts={"generator": {"en": "S"}},
            tokenizer=len,
            output_budgets={},
            budget=None,
        )


def test_parse_translation_output_rejects_malformed() -> None:
    assert _parse_translation_output("not json") is None
    assert _parse_translation_output('{"id": "x"}') is None
    assert _parse_translation_output('[{"id": "x", "text": ""}]') is None
    assert _parse_translation_output('[{"id": "", "text": "y"}]') is None
    assert _parse_translation_output('[{"id": 1, "text": "y"}]') is None


def test_split_paragraphs_empty_item() -> None:
    result = _split_paragraphs({"id": "a", "text": "x" * 20}, len, 10)
    assert result is None  # одиночный абзац больше лимита


def test_compare_rejects_duplicate_links_qid(tmp_path: Path) -> None:
    tasks_path = tmp_path / "tasks.jsonl"
    tasks_path.write_text("", encoding="utf-8")
    texts_path = tmp_path / "texts.jsonl"
    texts_path.write_text("", encoding="utf-8")
    sources_path = tmp_path / "sources.jsonl"
    sources_path.write_text("", encoding="utf-8")
    links_path = tmp_path / "links.jsonl"
    links_path.write_text(
        '{"qid": "Q1", "linked_qids": []}\n{"qid": "Q1", "linked_qids": []}\n',
        encoding="utf-8",
    )
    with pytest.raises(IntegrityError):
        run_compare(
            tasks_path,
            texts_path,
            sources_path,
            links_path,
            tmp_path,
            run_id="r1",
            tokenizer=len,
        )


def test_compare_empty_anchor_text(tmp_path: Path) -> None:
    tasks = [
        {
            "task_id": "c1",
            "track": "C",
            "task": "relatedness",
            "language": "ru",
            "domain": "history",
            "topic_id": "top1",
            "group_id": "g1",
            "split": "development",
            "instruction": "Q",
            "evidence_ids": [],
            "reference_id": "anchor",
            "target_bin": "1-512",
            "provenance": "editorial",
            "reserved": False,
        }
    ]
    texts = [
        {
            "text_id": "anchor",
            "source_ids": ["s1"],
            "language": "ru",
            "role": "anchor",
            "text": "",
            "sha256": "0" * 64,
            "sections": [],
            "lengths": {},
        }
    ]
    sources = [
        {
            "source_id": "s1",
            "dataset": "wiki",
            "revision": "r1",
            "locator": "unused",
            "retrieved_utc": "2027-01-01T00:00:00Z",
            "language": "ru",
            "license": "CC",
            "attribution": "a",
            "use_ok": True,
            "send_ok": True,
            "redistribute_ok": True,
            "reviewer": "r",
            "review_ref": "r1",
            "raw_sha256": "0" * 64,
            "clean_sha256": "0" * 64,
            "qid": "Q1",
        }
    ]
    tasks_path = tmp_path / "tasks.jsonl"
    tasks_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in tasks),
        encoding="utf-8",
    )
    texts_path = tmp_path / "texts.jsonl"
    texts_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in texts),
        encoding="utf-8",
    )
    sources_path = tmp_path / "sources.jsonl"
    sources_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in sources),
        encoding="utf-8",
    )
    links_path = tmp_path / "links.jsonl"
    links_path.write_text("", encoding="utf-8")
    with pytest.raises(InvalidInputError):
        run_compare(
            tasks_path,
            texts_path,
            sources_path,
            links_path,
            tmp_path,
            run_id="r1",
            tokenizer=len,
        )


def test_review_comparison_without_task(tmp_path: Path) -> None:
    pairs_path = tmp_path / "pairs.jsonl"
    pairs_path.write_text("", encoding="utf-8")
    comparisons_path = tmp_path / "comparisons.jsonl"
    comparisons_path.write_text(
        '{"comparison_id": "c1", "task_id": "absent", "left_pair": "p1", '
        '"right_pair": "p2", "stratum": "hard"}\n',
        encoding="utf-8",
    )
    texts_path = tmp_path / "texts.jsonl"
    texts_path.write_text("", encoding="utf-8")
    tasks_path = tmp_path / "tasks.jsonl"
    tasks_path.write_text("", encoding="utf-8")
    with pytest.raises(InvalidInputError):
        run_review(
            pairs_path,
            comparisons_path,
            texts_path,
            tasks_path,
            tmp_path,
            run_id="r1",
            providers={"mistral": object()},
            prompts={
                "review": {"en": "R"},
                "ab": {"en": "A"},
                "c": {"en": "C"},
                "views": ["V0", "V1", "V2"],
            },
            budget=None,
        )
