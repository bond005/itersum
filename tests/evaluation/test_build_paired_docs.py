"""E1/E6 tests: building paired documents from harness samples and JSONL."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

scripts_dir = Path(__file__).resolve().parents[2] / "scripts"
spec = importlib.util.spec_from_file_location(
    "build_paired_docs", scripts_dir / "build_paired_docs.py"
)
assert spec and spec.loader
build = importlib.util.module_from_spec(spec)
sys.modules["build_paired_docs"] = build
spec.loader.exec_module(build)


def test_rows_from_samples_plain_task(tmp_path: Path) -> None:
    samples = tmp_path / "samples.json"
    samples.write_text(
        json.dumps(
            {
                "cnn_dailymail": [
                    {
                        "doc_id": 0,
                        "target": "референс.",
                        "arguments": [["текст новости.", {"until": ["\n"]}]],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    rows = build.rows_from_samples(samples, "cnn_dailymail")
    assert rows == [{"id": "0", "text": "текст новости.", "reference": "референс."}]


def test_rows_from_samples_qmsum_extracts_question(tmp_path: Path) -> None:
    samples = tmp_path / "samples.json"
    context = (
        "Instructions.\n\nTranscript:\nговорит первый.\nговорит второй.\n\n"
        "Query: Query: О чём совещание?\n\nAnswer:"
    )
    samples.write_text(
        json.dumps(
            {"longbench_qmsum": [{"doc_id": "q1", "target": "итог.", "arguments": [[context, {}]]}]}
        ),
        encoding="utf-8",
    )
    rows = build.rows_from_samples(samples, "longbench_qmsum")
    assert rows[0]["question"] == "О чём совещание?"
    assert rows[0]["text"].endswith("говорит второй.")
    assert "Query:" not in str(rows[0]["text"])


def test_rows_from_samples_qmsum_without_query_raises(tmp_path: Path) -> None:
    samples = tmp_path / "samples.json"
    samples.write_text(
        json.dumps(
            {
                "longbench_qmsum": [
                    {"doc_id": "q2", "target": "итог.", "arguments": [["без вопроса", {}]]}
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="q2"):
        build.rows_from_samples(samples, "longbench_qmsum")


def test_rows_from_jsonl_with_list_reference(tmp_path: Path) -> None:
    source = tmp_path / "books.jsonl"
    source.write_text(
        json.dumps({"context": "текст книги.", "answer": ["сюжет."]}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    rows = build.rows_from_jsonl(source, context_key="context", reference_key="answer")
    assert rows == [{"id": "0", "text": "текст книги.", "reference": "сюжет."}]


def test_source_groups_merge_duplicate_texts() -> None:
    rows = [
        {"id": "a", "text": "одинаковый текст", "reference": "r"},
        {"id": "b", "text": "одинаковый текст", "reference": "r"},
        {"id": "c", "text": "другой текст", "reference": "r"},
    ]
    groups = build.source_groups(rows)
    assert groups["a"] == groups["b"]
    assert groups["a"] != groups["c"]


def test_write_docs_rejects_duplicate_ids(tmp_path: Path) -> None:
    rows = [
        {"id": "x", "text": "один", "reference": "r"},
        {"id": "x", "text": "два", "reference": "r"},
    ]
    with pytest.raises(ValueError, match="duplicate"):
        build.write_docs(rows, tmp_path / "docs.jsonl")
