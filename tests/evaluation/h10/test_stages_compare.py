"""H10-D6a milestone 2: compare stage (C anchors → pairs, comparisons)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from itersum.evaluation.h10.canonical import canonical_sha256
from itersum.evaluation.h10.errors import InvalidInputError
from itersum.evaluation.h10.stages import run_compare


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_jsonl(tmp_path: Path, name: str, rows: list[dict[str, Any]]) -> Path:
    path = tmp_path / name
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def page_row(
    text_id: str, source_id: str, text: str, *, domain: str, topic_id: str
) -> dict[str, Any]:
    return {
        "text_id": text_id,
        "source_ids": [source_id],
        "language": "ru",
        "role": "source",
        "text": text,
        "sha256": sha256(text),
        "sections": [],
        "lengths": {},
    }


def source_row(source_id: str, qid: str, *, domain: str, topic_id: str) -> dict[str, Any]:
    return {
        "source_id": source_id,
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
        "qid": qid,
        "domain": domain,
        "topic_id": topic_id,
    }


def task_row(task_id: str = "c1") -> dict[str, Any]:
    return {
        "task_id": task_id,
        "track": "C",
        "task": "relatedness",
        "language": "ru",
        "domain": "history",
        "topic_id": "top_anchor",
        "group_id": "g1",
        "split": "development",
        "instruction": "Which article is closer?",
        "evidence_ids": [],
        "reference_id": "anchor",
        "target_bin": "long",
        "provenance": "editorial",
        "reserved": False,
    }


def anchor_rows() -> list[dict[str, Any]]:
    return [
        {
            "text_id": "anchor",
            "source_ids": ["s_anchor"],
            "language": "ru",
            "role": "anchor",
            "text": "Якорная статья с достаточной длиной текста.",
            "sha256": sha256("Якорная статья с достаточной длиной текста."),
            "sections": [],
            "lengths": {},
        }
    ]


def standard_inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Якорь + три кандидата (связь, тот же класс, другой домен)."""
    pages = [
        page_row(
            "linked_page", "s_linked", "Статья напрямую связанная с якорем.", domain="history",
            topic_id="top_linked",
        ),
        page_row(
            "class_page", "s_class", "Статья того же класса без прямой связи.", domain="history",
            topic_id="top_anchor",
        ),
        page_row(
            "far_page", "s_far", "Статья из другого домена о другом.", domain="biology",
            topic_id="top_far",
        ),
    ]
    sources = [
        source_row("s_anchor", "Q1", domain="history", topic_id="top_anchor"),
        source_row("s_linked", "Q2", domain="history", topic_id="top_linked"),
        source_row("s_class", "Q3", domain="history", topic_id="top_anchor"),
        source_row("s_far", "Q4", domain="biology", topic_id="top_far"),
    ]
    links = [{"qid": "Q1", "linked_qids": ["Q2"]}]
    return (
        write_jsonl(tmp_path, "pages.jsonl", pages),
        write_jsonl(tmp_path, "sources.jsonl", sources),
        write_jsonl(tmp_path, "links.jsonl", links),
    )


def run(
    tmp_path: Path,
    tasks: list[dict[str, Any]],
    pages: Path,
    sources: Path,
    links: Path,
    **kwargs: Any,
) -> dict[str, int]:
    texts = anchor_rows() + read_jsonl(pages)
    return run_compare(
        write_jsonl(tmp_path, "tasks.jsonl", tasks),
        write_jsonl(tmp_path, "texts.jsonl", texts),
        sources,
        links,
        tmp_path,
        run_id="r1",
        tokenizer=lambda text: len(text),
        **kwargs,
    )


def test_happy_path_three_comparisons(tmp_path: Path) -> None:
    pages, sources, links = standard_inputs(tmp_path)
    summary = run(tmp_path, [task_row()], pages, sources, links)
    assert summary == {
        "rows_in": 1,
        "rows_ok": 1,
        "rows_excluded": 0,
        "rows_failed": 0,
        "rows_pending": 0,
    }
    pairs = read_jsonl(tmp_path / "pairs.jsonl")
    assert len(pairs) == 3
    origins = {pair["origin"] for pair in pairs}
    assert origins == {"Q2", "Q3", "Q4"}
    variants = {pair["variant"] for pair in pairs}
    assert variants == {"related", "distant"}
    comparisons = read_jsonl(tmp_path / "comparisons.jsonl")
    assert len(comparisons) == 3
    strata = sorted(c["stratum"] for c in comparisons)
    assert strata == ["easy", "easy", "hard"]
    hard = next(c for c in comparisons if c["stratum"] == "hard")
    left, right = sorted([hard["left_pair"], hard["right_pair"]])
    assert hard["left_pair"] == left and hard["right_pair"] == right


def test_canonical_pair_order_in_comparisons(tmp_path: Path) -> None:
    pages, sources, links = standard_inputs(tmp_path)
    run(tmp_path, [task_row()], pages, sources, links)
    for comparison in read_jsonl(tmp_path / "comparisons.jsonl"):
        assert comparison["left_pair"] < comparison["right_pair"]


def test_length_ratio_filters_and_hash_order_picks_next(tmp_path: Path) -> None:
    pages = [
        page_row("tiny", "s_tiny", "короткая", domain="history", topic_id="top_linked"),
        page_row(
            "linked_page", "s_linked", "Статья напрямую связанная с якорем.", domain="history",
            topic_id="top_linked",
        ),
        page_row(
            "class_page", "s_class", "Статья того же класса без прямой связи.", domain="history",
            topic_id="top_anchor",
        ),
        page_row(
            "far_page", "s_far", "Статья из другого домена о другом.", domain="biology",
            topic_id="top_far",
        ),
    ]
    sources = [
        source_row("s_anchor", "Q1", domain="history", topic_id="top_anchor"),
        source_row("s_tiny", "Q0", domain="history", topic_id="top_linked"),
        source_row("s_linked", "Q2", domain="history", topic_id="top_linked"),
        source_row("s_class", "Q3", domain="history", topic_id="top_anchor"),
        source_row("s_far", "Q4", domain="biology", topic_id="top_far"),
    ]
    links = [{"qid": "Q1", "linked_qids": ["Q0", "Q2"]}]
    summary = run(
        tmp_path,
        [task_row()],
        write_jsonl(tmp_path, "pages.jsonl", pages),
        write_jsonl(tmp_path, "sources.jsonl", sources),
        write_jsonl(tmp_path, "links.jsonl", links),
    )
    assert summary["rows_ok"] == 1
    pairs = read_jsonl(tmp_path / "pairs.jsonl")
    assert "Q0" not in {p["origin"] for p in pairs}
    assert "Q2" in {p["origin"] for p in pairs}


def test_linked_page_is_not_reused_as_same_class(tmp_path: Path) -> None:
    """Кандидат, который и связан, и того же класса, попадает только в категорию связи."""
    pages = [
        page_row(
            "dual",
            "s_dual",
            "Связанная и того же класса статья.",
            domain="history",
            topic_id="top_anchor",
        ),
        page_row(
            "class_page", "s_class", "Другая статья того же класса без связи.", domain="history",
            topic_id="top_anchor",
        ),
        page_row(
            "far_page", "s_far", "Статья из другого домена о другом.", domain="biology",
            topic_id="top_far",
        ),
    ]
    sources = [
        source_row("s_anchor", "Q1", domain="history", topic_id="top_anchor"),
        source_row("s_dual", "Q2", domain="history", topic_id="top_anchor"),
        source_row("s_class", "Q3", domain="history", topic_id="top_anchor"),
        source_row("s_far", "Q4", domain="biology", topic_id="top_far"),
    ]
    links = [{"qid": "Q1", "linked_qids": ["Q2"]}]
    summary = run(
        tmp_path,
        [task_row()],
        write_jsonl(tmp_path, "pages.jsonl", pages),
        write_jsonl(tmp_path, "sources.jsonl", sources),
        write_jsonl(tmp_path, "links.jsonl", links),
    )
    assert summary["rows_ok"] == 1
    pairs = read_jsonl(tmp_path / "pairs.jsonl")
    origins = {p["origin"] for p in pairs}
    assert origins == {"Q2", "Q3", "Q4"}


def test_infeasible_anchor_is_pending_with_exclusion(tmp_path: Path) -> None:
    pages = [
        page_row(
            "far_page", "s_far", "Статья из другого домена о другом.", domain="biology",
            topic_id="top_far",
        )
    ]
    sources = [
        source_row("s_anchor", "Q1", domain="history", topic_id="top_anchor"),
        source_row("s_far", "Q4", domain="biology", topic_id="top_far"),
    ]
    links = [{"qid": "Q1", "linked_qids": []}]
    summary = run(
        tmp_path,
        [task_row()],
        write_jsonl(tmp_path, "pages.jsonl", pages),
        write_jsonl(tmp_path, "sources.jsonl", sources),
        write_jsonl(tmp_path, "links.jsonl", links),
    )
    assert summary["rows_pending"] == 1
    assert not (tmp_path / "pairs.jsonl").exists()
    exclusions = read_jsonl(tmp_path / "exclusions.jsonl")
    assert len(exclusions) == 1
    assert exclusions[0]["stage"] == "compare"
    assert "infeasible anchor" in str(exclusions[0]["reason"])


def test_anchor_itself_never_enters_pool(tmp_path: Path) -> None:
    pages = [
        page_row(
            "anchor_copy",
            "s_anchor2",
            "Якорная статья с достаточной длиной текста.",
            domain="history",
            topic_id="top_anchor",
        ),
        page_row(
            "class_page",
            "s_class",
            "Статья того же класса без прямой связи.",
            domain="history",
            topic_id="top_anchor",
        ),
        page_row(
            "far_page", "s_far", "Статья из другого домена о другом.",
            domain="biology", topic_id="top_far",
        ),
    ]
    sources = [
        source_row("s_anchor", "Q1", domain="history", topic_id="top_anchor"),
        source_row("s_anchor2", "Q1", domain="history", topic_id="top_anchor"),
        source_row("s_class", "Q3", domain="history", topic_id="top_anchor"),
        source_row("s_far", "Q4", domain="biology", topic_id="top_far"),
    ]
    links = [{"qid": "Q1", "linked_qids": []}]
    summary = run(
        tmp_path,
        [task_row()],
        write_jsonl(tmp_path, "pages.jsonl", pages),
        write_jsonl(tmp_path, "sources.jsonl", sources),
        write_jsonl(tmp_path, "links.jsonl", links),
    )
    assert summary["rows_pending"] == 1  # нет кандидата-связи → якорь невыполним


def test_different_domain_must_differ(tmp_path: Path) -> None:
    pages = [
        page_row(
            "linked_page",
            "s_linked",
            "Статья напрямую связанная с якорем.",
            domain="history",
            topic_id="top_linked",
        ),
        page_row(
            "class_page",
            "s_class",
            "Статья того же класса без прямой связи.",
            domain="history",
            topic_id="top_anchor",
        ),
        page_row(
            "near_page", "s_near", "Статья того же домена о другом предмете вообще.",
            domain="history", topic_id="top_far",
        ),
    ]
    sources = [
        source_row("s_anchor", "Q1", domain="history", topic_id="top_anchor"),
        source_row("s_linked", "Q2", domain="history", topic_id="top_linked"),
        source_row("s_class", "Q3", domain="history", topic_id="top_anchor"),
        source_row("s_near", "Q4", domain="history", topic_id="top_far"),
    ]
    links = [{"qid": "Q1", "linked_qids": ["Q2"]}]
    summary = run(
        tmp_path,
        [task_row()],
        write_jsonl(tmp_path, "pages.jsonl", pages),
        write_jsonl(tmp_path, "sources.jsonl", sources),
        write_jsonl(tmp_path, "links.jsonl", links),
    )
    assert summary["rows_pending"] == 1


def test_non_c_tasks_excluded(tmp_path: Path) -> None:
    pages, sources, links = standard_inputs(tmp_path)
    summary = run(tmp_path, [dict(task_row(), track="A")], pages, sources, links)
    assert summary["rows_excluded"] == 1
    assert not (tmp_path / "pairs.jsonl").exists()


def test_unknown_field_rejected(tmp_path: Path) -> None:
    pages, sources, links = standard_inputs(tmp_path)
    with pytest.raises(InvalidInputError):
        run(tmp_path, [dict(task_row(), extra="x")], pages, sources, links)


def test_resume_idempotent(tmp_path: Path) -> None:
    pages, sources, links = standard_inputs(tmp_path)
    run(tmp_path, [task_row()], pages, sources, links)
    first = (tmp_path / "comparisons.jsonl").read_bytes()
    run(tmp_path, [task_row()], pages, sources, links)
    assert (tmp_path / "comparisons.jsonl").read_bytes() == first
    assert len(read_jsonl(tmp_path / "pairs.jsonl")) == 3


def test_stable_ids(tmp_path: Path) -> None:
    pages, sources, links = standard_inputs(tmp_path)
    run(tmp_path, [task_row()], pages, sources, links)
    pairs = {p["origin"]: p for p in read_jsonl(tmp_path / "pairs.jsonl")}
    for comparison in read_jsonl(tmp_path / "comparisons.jsonl"):
        left, right = sorted([comparison["left_pair"], comparison["right_pair"]])
        assert comparison["comparison_id"] == canonical_sha256(["comparison", [left, right]])
    linked_pair = pairs["Q2"]
    texts = read_jsonl(tmp_path / "texts.jsonl")
    linked_text = next(t for t in texts if t["text_id"] == "linked_page")
    assert linked_pair["pair_id"] == canonical_sha256(
        ["pair", "c1", "Q2", "linked_page"]
    )
    assert linked_pair["candidate_id"] == linked_text["text_id"]
