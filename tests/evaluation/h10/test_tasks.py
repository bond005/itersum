"""H10-D4a/D2: tasks.py — построитель задач A-трека из MTRAG."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from itersum.evaluation.h10.canonical import canonical_sha256, sha256_hex
from itersum.evaluation.h10.tasks import build_mtrag_a_tasks

BINS = (("1-512", 1, 512), ("513-1024", 513, 1024))


def write_jsonl(tmp_path: Path, name: str, rows: list[dict[str, Any]]) -> Path:
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def register_row(locator: str) -> dict[str, Any]:
    return {
        "dataset": "mtrag",
        "revision": "e0970de1",
        "locator": locator,
        "language": "en",
        "license": "Apache-2.0",
        "attribution": "IBM MTRAG",
        "use_ok": True,
        "send_ok": True,
        "redistribute_ok": True,
        "reviewer": "lead",
        "review_ref": "lead decision",
        "retrieved_utc": "2027-01-01T00:00:00Z",
    }


def sources_row(locator: str, source_id: str) -> dict[str, Any]:
    return {
        "source_id": source_id,
        "dataset": "mtrag",
        "revision": "e0970de1",
        "locator": locator,
        "retrieved_utc": "2027-01-01T00:00:00Z",
        "language": "en",
        "license": "Apache-2.0",
        "attribution": "IBM MTRAG",
        "use_ok": True,
        "send_ok": True,
        "redistribute_ok": True,
        "reviewer": "lead",
        "review_ref": "lead decision",
        "raw_sha256": "0" * 64,
        "clean_sha256": "0" * 64,
    }


def fixture(tmp_path: Path, max_per_bin: int = 2) -> tuple[Path, Path]:
    """Три задачи: короткий эталон (корзина 1-512) × 2, длинный (513-1024) × 1."""
    locators = {}
    contents = {
        "a": ("What is A?", "Alpha", 10),
        "b": ("What is B?", "Beta", 20),
        "c": ("What is C?", "G" * 600, 600),
    }
    for key, (instruction, target, _length) in contents.items():
        locator = tmp_path / f"mtrag-{key}.json"
        locator.write_text(
            json.dumps(
                {
                    "task_id": f"conv-{key}<::>1",
                    "instruction": instruction,
                    "history": [],
                    "contexts": [{"document_id": "d1", "text": "Evidence " + key + "."}],
                    "target": {"text": target},
                }
            ),
            encoding="utf-8",
        )
        locators[key] = str(locator)
    register = write_jsonl(
        tmp_path,
        "register.jsonl",
        [register_row(locators[key]) for key in ("a", "b", "c")],
    )
    sources = write_jsonl(
        tmp_path,
        "sources.jsonl",
        [sources_row(locators[key], f"s-{key}") for key in ("a", "b", "c")],
    )
    write_jsonl(
        tmp_path,
        "split.jsonl",
        [
            {
                "group_id": "g1",
                "split": "pilot",
                "reserved": False,
                "source_ids": ["s-a", "s-b", "s-c"],
            }
        ],
    )
    write_jsonl(
        tmp_path,
        "reference.jsonl",
        [
            {"task_id": "conv-a<::>1", "Collection": "mt-rag-clapnq-1"},
            {"task_id": "conv-b<::>1", "Collection": "mt-rag-gov-2"},
            {"task_id": "conv-c<::>1", "Collection": "mt-rag-fiqa-3"},
        ],
    )
    return register, sources


def test_builds_rows_and_bins(tmp_path: Path) -> None:
    register, sources = fixture(tmp_path)
    counts = build_mtrag_a_tasks(
        register,
        sources,
        tmp_path / "split.jsonl",
        tmp_path,
        count_tokens=len,
        bins=BINS,
        max_per_bin=2,
        reference=tmp_path / "reference.jsonl",
    )
    assert counts["rows"] == 3
    assert counts["selected"] == 3
    assert counts["overflow"] == 0
    assert counts["texts_added"] == 6  # 3 evidence + 3 reference
    assert counts["tasks_added"] == 3
    tasks = read_jsonl(tmp_path / "tasks.jsonl")
    by_topic = {t["topic_id"]: t for t in tasks}
    assert set(by_topic) == {"conv-a", "conv-b", "conv-c"}
    assert by_topic["conv-a"]["target_bin"] == "1-512"
    assert by_topic["conv-b"]["target_bin"] == "1-512"
    assert by_topic["conv-c"]["target_bin"] == "513-1024"
    assert by_topic["conv-a"]["domain"] == "wikipedia"
    assert by_topic["conv-b"]["domain"] == "government"
    assert by_topic["conv-c"]["domain"] == "finance"
    assert all(t["track"] == "A" and t["task"] == "grounded_qa" for t in tasks)
    assert all(t["provenance"] == "editorial" and t["reserved"] is False for t in tasks)
    assert all(t["split"] == "pilot" and t["group_id"] == "g1" for t in tasks)
    texts = read_jsonl(tmp_path / "texts.jsonl")
    roles = {r["role"] for r in texts}
    assert roles == {"source", "reference"}
    for row in texts:
        assert row["language"] == "en"
        assert row["sections"] == []
        assert row["lengths"] == {}
        assert row["sha256"] == sha256_hex(row["text"].encode("utf-8"))
    references = [r for r in texts if r["role"] == "reference"]
    assert {len(r["text"]) for r in references} == {4, 5, 600}


def test_task_id_matches_d4a_formula(tmp_path: Path) -> None:
    register, sources = fixture(tmp_path)
    build_mtrag_a_tasks(
        register,
        sources,
        tmp_path / "split.jsonl",
        tmp_path,
        count_tokens=len,
        bins=BINS,
        max_per_bin=2,
    )
    tasks = read_jsonl(tmp_path / "tasks.jsonl")
    texts = read_jsonl(tmp_path / "texts.jsonl")
    ref_by_id = {r["text_id"]: r for r in texts if r["role"] == "reference"}
    for key in ("a", "b", "c"):
        locator = str(tmp_path / f"mtrag-{key}.json")
        ref = ref_by_id[canonical_sha256(
            ["text", "reference", [f"s-{key}"], sha256_hex(ref_text_for(key).encode())]
        )]
        expected = canonical_sha256(["task", "A", "en", locator, ref["text_id"]])
        assert expected in {t["task_id"] for t in tasks}
    for task in tasks:
        ref = ref_by_id[task["reference_id"]]
        assert task["reference_id"] == canonical_sha256(
            ["text", "reference", sorted(ref["source_ids"]), sha256_hex(ref["text"].encode())]
        )
        assert task["evidence_ids"] and all(isinstance(e, str) for e in task["evidence_ids"])


def ref_text_for(key: str) -> str:
    return {"a": "Alpha", "b": "Beta", "c": "G" * 600}[key]


def test_idempotent_second_run_adds_nothing(tmp_path: Path) -> None:
    register, sources = fixture(tmp_path)
    first = build_mtrag_a_tasks(
        register, sources, tmp_path / "split.jsonl", tmp_path, count_tokens=len, bins=BINS
    )
    second = build_mtrag_a_tasks(
        register, sources, tmp_path / "split.jsonl", tmp_path, count_tokens=len, bins=BINS
    )
    assert second["texts_added"] == 0
    assert second["tasks_added"] == 0
    assert first["tasks_added"] == 3


def test_quota_caps_per_bin_in_lexicographic_order(tmp_path: Path) -> None:
    register, sources = fixture(tmp_path)
    counts = build_mtrag_a_tasks(
        register,
        sources,
        tmp_path / "split.jsonl",
        tmp_path,
        count_tokens=len,
        bins=BINS,
        max_per_bin=1,
    )
    assert counts["selected"] == 2  # по одной на корзину
    tasks = read_jsonl(tmp_path / "tasks.jsonl")
    bins_ = {t["target_bin"] for t in tasks}
    assert bins_ == {"1-512", "513-1024"}
    short = [t for t in tasks if t["target_bin"] == "1-512"]
    assert len(short) == 1
    assert short[0]["topic_id"] == "conv-a"  # лексикографически первая


def test_overflow_counted_and_excluded(tmp_path: Path) -> None:
    register, sources = fixture(tmp_path)
    counts = build_mtrag_a_tasks(
        register,
        sources,
        tmp_path / "split.jsonl",
        tmp_path,
        count_tokens=len,
        bins=(("1-512", 1, 512),),
    )
    assert counts["overflow"] == 1
    assert counts["selected"] == 2


def test_unknown_source_skipped(tmp_path: Path) -> None:
    register, sources = fixture(tmp_path)
    rows = read_jsonl(sources)
    rows = [r for r in rows if r["source_id"] != "s-a"]
    write_jsonl(tmp_path, "sources.jsonl", rows)
    counts = build_mtrag_a_tasks(
        register,
        tmp_path / "sources.jsonl",
        tmp_path / "split.jsonl",
        tmp_path,
        count_tokens=len,
        bins=BINS,
    )
    assert counts["skipped"] == 1
    assert counts["selected"] == 2


def test_invalid_locator_failed(tmp_path: Path) -> None:
    register, sources = fixture(tmp_path)
    bad = tmp_path / "mtrag-bad.json"
    bad.write_text("{not json", encoding="utf-8")
    rows = read_jsonl(register)
    rows.append(register_row(str(bad)))
    write_jsonl(tmp_path, "register.jsonl", rows)
    sources_rows = read_jsonl(sources)
    sources_rows.append(sources_row(str(bad), "s-bad"))
    write_jsonl(tmp_path, "sources.jsonl", sources_rows)
    split_rows = read_jsonl(tmp_path / "split.jsonl")
    split_rows[0]["source_ids"] = split_rows[0]["source_ids"] + ["s-bad"]
    write_jsonl(tmp_path, "split.jsonl", split_rows)
    counts = build_mtrag_a_tasks(
        register,
        sources,
        tmp_path / "split.jsonl",
        tmp_path,
        count_tokens=len,
        bins=BINS,
    )
    assert counts["failed"] == 1


def test_missing_instruction_rejected(tmp_path: Path) -> None:
    register, sources = fixture(tmp_path)
    bad = tmp_path / "mtrag-bad2.json"
    bad.write_text(
        json.dumps({"task_id": "x", "contexts": [{"text": "e"}], "target": {"text": "t"}})
    )
    rows = read_jsonl(register)
    rows.append(register_row(str(bad)))
    write_jsonl(tmp_path, "register.jsonl", rows)
    sources_rows = read_jsonl(sources)
    sources_rows.append(sources_row(str(bad), "s-bad2"))
    write_jsonl(tmp_path, "sources.jsonl", sources_rows)
    split_rows = read_jsonl(tmp_path / "split.jsonl")
    split_rows[0]["source_ids"] = split_rows[0]["source_ids"] + ["s-bad2"]
    write_jsonl(tmp_path, "split.jsonl", split_rows)
    counts = build_mtrag_a_tasks(
        register,
        sources,
        tmp_path / "split.jsonl",
        tmp_path,
        count_tokens=len,
        bins=BINS,
    )
    assert counts["failed"] == 1
