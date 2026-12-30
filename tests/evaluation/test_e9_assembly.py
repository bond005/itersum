"""E9-D4 tests: run loading, inventory validation and report assembly."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from itersum.evaluation import e9_assembly, runs
from itersum.evaluation.paired import BASELINE_METHOD, ITERSUM_METHOD


def make_run_dir(tmp_path: Path, *, run_id: str = "r1", language: str = "en",
                 task: str = "longbench_gov_report", kind: str = "acceptance",
                 expected_ids: tuple[str, ...] = ("a", "b")) -> Path:
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    manifest = runs.RunManifest(
        run_id=run_id,
        kind=kind,
        task=task,
        language=language,
        git_revision="rev",
        created_at="2026-12-30T00:00:00+00:00",
        input_sha256="in",
        config={"max_input_tokens": 16384},
        metric_names=("bertscore", "rouge-2"),
        metrics_hash="h",
        expected_ids=expected_ids,
    )
    runs.save_manifest(manifest, run_dir / "manifest.json")
    return run_dir


def write_rows(run_dir: Path, rows: list[dict[str, object]]) -> None:
    with (run_dir / "paired_results.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def base_row(id_: str, method: str, source: int = 1000, usable: int = 800) -> dict[str, object]:
    return {
        "id": id_,
        "method": method,
        "summary": "s",
        "length_tokens": 3,
        "requests": 1,
        "input_tokens": 10,
        "output_tokens": 3,
        "cache_hits": 0,
        "wall_time_s": 0.1,
        "error": None,
        "source_tokens": source,
        "usable_tokens": usable,
        "length_ratio": source / usable,
        "processed_source_tokens": source,
        "chunk_count": 1,
        "depth": 1,
        "warnings": [],
        "forced_final": False,
        "input_truncated": False,
        "accepted_candidates": 1,
        "rejected_candidates": 0,
    }


def write_metrics(run_dir: Path, values: dict[str, dict[str, float]]) -> None:
    with (run_dir / "metrics.jsonl").open("w", encoding="utf-8") as handle:
        for key, metrics in sorted(values.items()):
            id_, method = key.split("/")
            handle.write(
                json.dumps(
                    {"id": id_, "method": method, "metrics": metrics, "hash": "h"},
                    ensure_ascii=False,
                )
                + "\n"
            )


def test_load_run_round_trip(tmp_path: Path) -> None:
    run_dir = make_run_dir(tmp_path)
    write_rows(run_dir, [base_row("a", BASELINE_METHOD), base_row("a", ITERSUM_METHOD)])
    write_metrics(
        run_dir,
        {
            "a/baseline": {"bertscore": 0.5, "rouge-2": 0.1},
            "a/itersum": {"bertscore": 0.6, "rouge-2": 0.2},
        },
    )
    loaded = e9_assembly.load_run(run_dir)
    assert loaded.manifest.run_id == "r1"
    assert len(loaded.rows) == 2
    assert loaded.metrics[("a", "itersum")]["bertscore"] == pytest.approx(0.6)


def test_load_run_rejects_missing_metrics(tmp_path: Path) -> None:
    run_dir = make_run_dir(tmp_path)
    write_rows(run_dir, [base_row("a", BASELINE_METHOD), base_row("a", ITERSUM_METHOD)])
    write_metrics(run_dir, {"a/itersum": {"bertscore": 0.6}})
    with pytest.raises(ValueError, match="a"):
        e9_assembly.load_run(run_dir)


def test_load_run_rejects_metric_without_rows(tmp_path: Path) -> None:
    run_dir = make_run_dir(tmp_path)
    write_rows(run_dir, [base_row("a", BASELINE_METHOD), base_row("a", ITERSUM_METHOD)])
    write_metrics(
        run_dir,
        {
            "a/baseline": {"bertscore": 0.5},
            "a/itersum": {"bertscore": 0.6},
            "ghost/itersum": {"bertscore": 0.9},
        },
    )
    with pytest.raises(ValueError, match="ghost"):
        e9_assembly.load_run(run_dir)


def test_validate_inventory_acceptance_requires_all_ids(tmp_path: Path) -> None:
    run_dir = make_run_dir(tmp_path, expected_ids=("a", "b"))
    write_rows(run_dir, [base_row("a", BASELINE_METHOD), base_row("a", ITERSUM_METHOD)])
    write_metrics(
        run_dir,
        {"a/baseline": {"bertscore": 0.5}, "a/itersum": {"bertscore": 0.6}},
    )
    loaded = e9_assembly.load_run(run_dir)
    problems = e9_assembly.validate_inventory(loaded)
    assert any("b" in problem for problem in problems)


def test_validate_inventory_acceptance_ok_when_complete(tmp_path: Path) -> None:
    run_dir = make_run_dir(tmp_path, expected_ids=("a",))
    write_rows(run_dir, [base_row("a", BASELINE_METHOD), base_row("a", ITERSUM_METHOD)])
    write_metrics(
        run_dir,
        {"a/baseline": {"bertscore": 0.5}, "a/itersum": {"bertscore": 0.6}},
    )
    loaded = e9_assembly.load_run(run_dir)
    assert e9_assembly.validate_inventory(loaded) == []


def test_validate_inventory_pilot_needs_no_expected_ids(tmp_path: Path) -> None:
    run_dir = make_run_dir(tmp_path, kind="pilot", expected_ids=())
    write_rows(run_dir, [base_row("a", BASELINE_METHOD), base_row("a", ITERSUM_METHOD)])
    write_metrics(
        run_dir,
        {"a/baseline": {"bertscore": 0.5}, "a/itersum": {"bertscore": 0.6}},
    )
    loaded = e9_assembly.load_run(run_dir)
    assert e9_assembly.validate_inventory(loaded) == []


def test_assemble_statistics(tmp_path: Path) -> None:
    run_dir = make_run_dir(tmp_path, expected_ids=("a", "b"))
    write_rows(
        run_dir,
        [
            base_row("a", BASELINE_METHOD, source=801),
            base_row("a", ITERSUM_METHOD, source=801),
            base_row("b", BASELINE_METHOD, source=900),
            base_row("b", ITERSUM_METHOD, source=900),
        ],
    )
    write_metrics(
        run_dir,
        {
            "a/baseline": {"bertscore": 0.5, "rouge-2": 0.1},
            "a/itersum": {"bertscore": 0.6, "rouge-2": 0.2},
            "b/baseline": {"bertscore": 0.7, "rouge-2": 0.2},
            "b/itersum": {"bertscore": 0.8, "rouge-2": 0.3},
        },
    )
    assembled = e9_assembly.assemble_statistics({"en": [e9_assembly.load_run(run_dir)]})
    en = assembled["en"]
    assert en.tasks == ("longbench_gov_report",)
    assert en.planned == 2
    assert en.succeeded == 2
    assert en.failed_ids == ()
    bert = next(g for g in en.groups if g.metric == "bertscore")
    assert bert.n_pairs == 2
    assert bert.mean_delta == pytest.approx(0.1)
    assert bert.ci_low is not None and bert.ci_high is not None
    assert en.rejection_share == pytest.approx(0.0)


def test_assemble_rejects_duplicate_ids_across_runs(tmp_path: Path) -> None:
    first = make_run_dir(tmp_path, run_id="r1", task="t1")
    second = make_run_dir(tmp_path, run_id="r2", task="t2")
    for run_dir in (first, second):
        write_rows(run_dir, [base_row("a", BASELINE_METHOD), base_row("a", ITERSUM_METHOD)])
        write_metrics(
            run_dir,
            {"a/baseline": {"bertscore": 0.5}, "a/itersum": {"bertscore": 0.6}},
        )
    loaded = [e9_assembly.load_run(first), e9_assembly.load_run(second)]
    with pytest.raises(ValueError, match="duplicate"):
        e9_assembly.assemble_statistics({"en": loaded})
