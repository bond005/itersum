"""H10-D6a milestone 2: aggregate stage (reviews → labels, facts, agreement)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from itersum.evaluation.h10.errors import InvalidInputError
from itersum.evaluation.h10.stages import run_aggregate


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


def pair_rows() -> list[dict[str, Any]]:
    return [
        {
            "pair_id": "p1",
            "task_id": "t1",
            "candidate_id": "cand1",
            "origin": "qwen",
            "variant": "core",
            "bin_ref": "long",
            "bin_cand": "long",
            "status": "ok",
        },
        {
            "pair_id": "p2",
            "task_id": "t2",
            "candidate_id": "cand2",
            "origin": "qwen",
            "variant": "translation",
            "bin_ref": "long",
            "bin_cand": "long",
            "status": "ok",
        },
    ]


def comparison_rows() -> list[dict[str, Any]]:
    return [
        {
            "comparison_id": "comp1",
            "task_id": "c1",
            "left_pair": "p1",
            "right_pair": "p2",
            "stratum": "hard",
        }
    ]


def review(item_id: str, reviewer: str, view: int, **fields: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "review_id": f"r-{item_id}-{reviewer}-{view}",
        "item_id": item_id,
        "reviewer_id": reviewer,
        "kind": "model",
        "view": view,
        "order": "RC",
        "status": "ok",
        "reason": "ok",
    }
    row.update(fields)
    return row


def run(
    tmp_path: Path,
    reviews: list[dict[str, Any]],
    *,
    pairs: list[dict[str, Any]] | None = None,
    comparisons: list[dict[str, Any]] | None = None,
) -> dict[str, int]:
    return run_aggregate(
        write_jsonl(tmp_path, "reviews.jsonl", reviews),
        write_jsonl(tmp_path, "pairs.jsonl", pairs if pairs is not None else pair_rows()),
        write_jsonl(
            tmp_path,
            "comparisons.jsonl",
            comparisons if comparisons is not None else comparison_rows(),
        ),
        tmp_path,
        run_id="r1",
    )


def test_d4b_example_quality(tmp_path: Path) -> None:
    reviews = [
        review("p1", "mistral", 0, score=10),
        review("p1", "mistral", 1, score=8),
        review("p1", "mistral", 2, score=9),
        review("p1", "glm", 0, score=4),
        review("p1", "glm", 1, score=7),
        review("p1", "glm", 2, score=5),
    ]
    summary = run(tmp_path, reviews, pairs=[pair_rows()[0]], comparisons=[])
    assert summary["rows_ok"] == 1
    labels = {row["item_id"]: row for row in read_jsonl(tmp_path / "labels.jsonl")}
    assert labels["p1"]["mistral"] == 0.9
    assert labels["p1"]["glm"] == 0.5
    assert labels["p1"]["quality"] == 0.7
    assert labels["p1"]["n_valid"] == 6
    assert labels["p1"]["status"] == "ok"
    assert not (tmp_path / "facts.jsonl").exists()  # для A фактов нет


def test_five_of_six_gives_no_quality(tmp_path: Path) -> None:
    reviews = [
        review("p1", "mistral", 0, score=10),
        review("p1", "mistral", 1, score=8),
        review("p1", "mistral", 2, score=9),
        review("p1", "glm", 0, score=4),
        review("p1", "glm", 1, score=7),
    ]
    summary = run(tmp_path, reviews, pairs=[pair_rows()[0]], comparisons=[])
    assert summary["rows_failed"] == 1
    labels = {row["item_id"]: row for row in read_jsonl(tmp_path / "labels.jsonl")}
    assert "quality" not in labels["p1"]
    assert labels["p1"]["n_valid"] == 5
    assert labels["p1"]["status"] == "failed"
    assert "5 of 6" in str(labels["p1"]["reason"])


def test_b_track_facts_medians(tmp_path: Path) -> None:
    reviews = [
        review("p2", "mistral", 0, score=10, coverage=9, support=9),
        review("p2", "mistral", 1, score=8, coverage=6, support=6),
        review("p2", "mistral", 2, score=9, coverage=8, support=7),
        review("p2", "glm", 0, score=4, coverage=5, support=5),
        review("p2", "glm", 1, score=7, coverage=4, support=4),
        review("p2", "glm", 2, score=5, coverage=3, support=3),
    ]
    run(tmp_path, reviews, comparisons=[])
    facts = read_jsonl(tmp_path / "facts.jsonl")
    by_reviewer = {row["reviewer_id"]: row for row in facts}
    assert by_reviewer["mistral"]["coverage"] == 8
    assert by_reviewer["mistral"]["support"] == 7
    assert by_reviewer["glm"]["coverage"] == 4
    assert by_reviewer["glm"]["support"] == 4


def test_missing_judge_not_imputed_as_zero(tmp_path: Path) -> None:
    reviews = [
        review("p1", "mistral", 0, score=10),
        review("p1", "mistral", 1, score=8),
        review("p1", "mistral", 2, score=9),
        review("p1", "glm", 0, score=4),
        review("p1", "glm", 1, score=7),
        review("p1", "glm", 2, score=5),
        review("p2", "mistral", 0, score=10),
        review("p2", "mistral", 1, score=8),
        review("p2", "mistral", 2, score=9),
    ]
    run(tmp_path, reviews, comparisons=[])
    labels = {row["item_id"]: row for row in read_jsonl(tmp_path / "labels.jsonl")}
    assert "glm" not in labels["p2"]
    assert "quality" not in labels["p2"]


def test_c_consensus_requires_four_identical(tmp_path: Path) -> None:
    reviews = [
        review("comp1", "mistral", 0, choice="left"),
        review("comp1", "mistral", 1, choice="left"),
        review("comp1", "glm", 0, choice="left"),
        review("comp1", "glm", 1, choice="left"),
    ]
    summary = run(tmp_path, reviews, pairs=[])
    assert summary["rows_ok"] == 1
    labels = {row["item_id"]: row for row in read_jsonl(tmp_path / "labels.jsonl")}
    assert labels["comp1"]["choice"] == "left"
    assert labels["comp1"]["n_valid"] == 4


def test_c_no_consensus_is_not_negative(tmp_path: Path) -> None:
    reviews = [
        review("comp1", "mistral", 0, choice="left"),
        review("comp1", "mistral", 1, choice="left"),
        review("comp1", "glm", 0, choice="right"),
        review("comp1", "glm", 1, choice="right"),
    ]
    summary = run(tmp_path, reviews, pairs=[])
    assert summary["rows_ok"] == 1
    labels = {row["item_id"]: row for row in read_jsonl(tmp_path / "labels.jsonl")}
    assert "choice" not in labels["comp1"]
    assert labels["comp1"]["status"] == "ok"
    assert "no consensus" in str(labels["comp1"]["reason"])


def test_c_insufficient_is_indeterminate(tmp_path: Path) -> None:
    reviews = [
        review("comp1", "mistral", 0, choice="left"),
        review("comp1", "mistral", 1, choice="left"),
        review("comp1", "glm", 0, choice="left"),
        review("comp1", "glm", 1, choice="insufficient"),
    ]
    summary = run(tmp_path, reviews, pairs=[])
    assert summary["rows_ok"] == 1
    labels = {row["item_id"]: row for row in read_jsonl(tmp_path / "labels.jsonl")}
    assert "choice" not in labels["comp1"]
    assert "indeterminate" in str(labels["comp1"]["reason"])


def test_human_mean_of_first_two(tmp_path: Path) -> None:
    reviews = [
        review("p1", "mistral", 0, score=10),
        review("p1", "mistral", 1, score=8),
        review("p1", "mistral", 2, score=9),
        review("p1", "glm", 0, score=4),
        review("p1", "glm", 1, score=7),
        review("p1", "glm", 2, score=5),
        {
            "review_id": "h1",
            "item_id": "p1",
            "reviewer_id": "reader1",
            "kind": "human",
            "view": 0,
            "order": "RC",
            "status": "ok",
            "score": 8,
        },
        {
            "review_id": "h2",
            "item_id": "p1",
            "reviewer_id": "reader2",
            "kind": "human",
            "view": 0,
            "order": "CR",
            "status": "ok",
            "score": 6,
        },
        {
            "review_id": "h3",
            "item_id": "p1",
            "reviewer_id": "reader3",
            "kind": "human",
            "view": 1,
            "order": "RC",
            "status": "ok",
            "score": 2,
        },
    ]
    run(tmp_path, reviews, comparisons=[])
    labels = {row["item_id"]: row for row in read_jsonl(tmp_path / "labels.jsonl")}
    assert labels["p1"]["human"] == 0.7


def test_human_choice_requires_agreement(tmp_path: Path) -> None:
    reviews = [
        review("comp1", "mistral", 0, choice="left"),
        review("comp1", "mistral", 1, choice="left"),
        review("comp1", "glm", 0, choice="left"),
        review("comp1", "glm", 1, choice="left"),
        {
            "review_id": "h1",
            "item_id": "comp1",
            "reviewer_id": "reader1",
            "kind": "human",
            "view": 0,
            "order": "LR",
            "status": "ok",
            "choice": "left",
        },
        {
            "review_id": "h2",
            "item_id": "comp1",
            "reviewer_id": "reader2",
            "kind": "human",
            "view": 0,
            "order": "LR",
            "status": "ok",
            "choice": "right",
        },
    ]
    run(tmp_path, reviews, pairs=[])
    labels = {row["item_id"]: row for row in read_jsonl(tmp_path / "labels.jsonl")}
    assert "human_choice" not in labels["comp1"]
    agreeing = [
        dict(r, choice="left", review_id="h2") if r["review_id"] == "h2" else r
        for r in reviews
    ]
    run(tmp_path, agreeing, pairs=[])
    labels = {row["item_id"]: row for row in read_jsonl(tmp_path / "labels.jsonl")}
    assert labels["comp1"]["human_choice"] == "left"


def test_agreement_model_side(tmp_path: Path) -> None:
    reviews = [
        review("p1", "mistral", 0, score=10),
        review("p1", "mistral", 1, score=8),
        review("p1", "mistral", 2, score=9),
        review("p1", "glm", 0, score=4),
        review("p1", "glm", 1, score=7),
        review("p1", "glm", 2, score=5),
    ]
    run(tmp_path, reviews, comparisons=[])
    agreement = {row["item_id"]: row for row in read_jsonl(tmp_path / "agreement.jsonl")}
    assert agreement["p1"]["mistral"] == 0.9
    assert agreement["p1"]["glm"] == 0.5
    assert agreement["p1"]["n_valid"] == 6


def test_unknown_field_rejected(tmp_path: Path) -> None:
    with pytest.raises(InvalidInputError):
        run(tmp_path, [dict(review("p1", "mistral", 0, score=5), extra="x")], comparisons=[])


def test_pending_pair_not_aggregated(tmp_path: Path) -> None:
    reviews = [
        review("p1", "mistral", 0, score=10),
        review("p1", "mistral", 1, score=8),
        review("p1", "mistral", 2, score=9),
        review("p1", "glm", 0, score=4),
        review("p1", "glm", 1, score=7),
        review("p1", "glm", 2, score=5),
    ]
    pairs = [pair_rows()[0], dict(pair_rows()[1], status="pending")]
    summary = run(tmp_path, reviews, pairs=pairs, comparisons=[])
    assert summary["rows_in"] == 1
    assert summary["rows_ok"] == 1
    labels = {row["item_id"]: row for row in read_jsonl(tmp_path / "labels.jsonl")}
    assert set(labels) == {"p1"}


def test_human_choice_ignores_third_review(tmp_path: Path) -> None:
    """D4b: human_choice считается ровно по двум оценкам; третий разбор не входит."""
    reviews = [
        review("comp1", "mistral", 0, choice="left"),
        review("comp1", "mistral", 1, choice="left"),
        review("comp1", "glm", 0, choice="left"),
        review("comp1", "glm", 1, choice="left"),
        {
            "review_id": "h1",
            "item_id": "comp1",
            "reviewer_id": "reader1",
            "kind": "human",
            "view": 0,
            "order": "LR",
            "status": "ok",
            "choice": "left",
        },
        {
            "review_id": "h2",
            "item_id": "comp1",
            "reviewer_id": "reader2",
            "kind": "human",
            "view": 0,
            "order": "LR",
            "status": "ok",
            "choice": "left",
        },
        {
            "review_id": "h3",
            "item_id": "comp1",
            "reviewer_id": "reader3",
            "kind": "human",
            "view": 0,
            "order": "LR",
            "status": "ok",
            "choice": "right",
        },
    ]
    run(tmp_path, reviews, pairs=[])
    labels = {row["item_id"]: row for row in read_jsonl(tmp_path / "labels.jsonl")}
    assert "human_choice" not in labels["comp1"]


def test_human_choice_reversed_disagreement(tmp_path: Path) -> None:
    """Несогласная пара «right, left» не даёт human_choice (различает == и >=)."""
    reviews = [
        review("comp1", "mistral", 0, choice="left"),
        review("comp1", "mistral", 1, choice="left"),
        review("comp1", "glm", 0, choice="left"),
        review("comp1", "glm", 1, choice="left"),
        {
            "review_id": "h1",
            "item_id": "comp1",
            "reviewer_id": "reader1",
            "kind": "human",
            "view": 0,
            "order": "LR",
            "status": "ok",
            "choice": "right",
        },
        {
            "review_id": "h2",
            "item_id": "comp1",
            "reviewer_id": "reader2",
            "kind": "human",
            "view": 0,
            "order": "LR",
            "status": "ok",
            "choice": "left",
        },
    ]
    run(tmp_path, reviews, pairs=[])
    labels = {row["item_id"]: row for row in read_jsonl(tmp_path / "labels.jsonl")}
    assert "human_choice" not in labels["comp1"]
