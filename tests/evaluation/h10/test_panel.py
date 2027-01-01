"""H10-D4c: панель калибровочной разметки (panel.py)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest

from itersum.evaluation.h10.canonical import canonical_sha256
from itersum.evaluation.h10.errors import IntegrityError, InvalidInputError
from itersum.evaluation.h10.panel import build_panel, ingest_panel


def write_jsonl(root: Path, name: str, rows: list[dict[str, Any]]) -> Path:
    path = root / name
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


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def panel_tables(root: Path, n_pairs: int = 6) -> None:
    tasks = []
    pairs = []
    texts = []
    for i in range(n_pairs):
        task_id = f"t{i}"
        pair_id = f"p{i}"
        ref_id = f"r{i}"
        cand_id = f"c{i}"
        tasks.append(
            {
                "task_id": task_id, "track": "A", "task": "grounded_qa",
                "language": "en", "domain": "science", "topic_id": f"top{i}",
                "group_id": f"{i:040x}", "split": "pilot", "instruction": f"Q{i}?",
                "evidence_ids": [], "reference_id": ref_id, "target_bin": "1-512",
                "provenance": "editorial", "reserved": False,
            }
        )
        pairs.append(
            {
                "pair_id": pair_id, "task_id": task_id, "candidate_id": cand_id,
                "origin": "qwen", "variant": "core", "bin_ref": "1-512",
                "bin_cand": "1-512", "status": "ok",
            }
        )
        texts.append(
            {
                "text_id": ref_id, "source_ids": [], "language": "en",
                "role": "reference", "text": f"Reference answer {i}.",
                "sha256": "0" * 64, "sections": [], "lengths": {},
            }
        )
        texts.append(
            {
                "text_id": cand_id, "source_ids": [], "language": "en",
                "role": "candidate",
                "text": f"Candidate answer {i}. Written by model Qwen.",
                "sha256": "0" * 64, "sections": [], "lengths": {},
            }
        )
    write_jsonl(root, "tasks.jsonl", tasks)
    write_jsonl(root, "pairs.jsonl", pairs)
    write_jsonl(root, "texts.jsonl", texts)
    (root / "comparisons.jsonl").write_text("", encoding="utf-8")


def test_build_forms_and_mapping(tmp_path: Path) -> None:
    panel_tables(tmp_path)
    counts = build_panel(tmp_path, readers=("h1", "h2"), repeat_ratio=0.0)
    assert counts["items"] == 6
    assert counts["forms"] == 2
    for reader in ("h1", "h2"):
        rows = read_csv(tmp_path / "panel" / "forms" / f"{reader}.csv")
        assert len(rows) == 6
        for row in rows:
            assert row["instruction"].startswith("Q")
            assert row["order"] in ("RC", "CR")
            if row["order"] == "RC":
                assert row["text_a"].startswith("Reference")
                assert row["text_b"].startswith("Candidate")
            else:
                assert row["text_a"].startswith("Candidate")
                assert row["text_b"].startswith("Reference")
            assert "p" not in row["form_id"]  # нейтральные ID без pair_id
    mapping = json.loads((tmp_path / "panel" / "mapping.json").read_text())
    assert set(mapping["readers"]) == {"h1", "h2"}
    assert len(mapping["mapping"]) == 12
    for meta in mapping["mapping"].values():
        assert meta["track"] == "ab"
        assert meta["repeat"] is False
        assert meta["reader"] in ("h1", "h2")


def test_orders_randomized_per_reader(tmp_path: Path) -> None:
    panel_tables(tmp_path, n_pairs=12)
    build_panel(tmp_path, readers=("h1", "h2"), repeat_ratio=0.0)
    orders = {}
    for reader in ("h1", "h2"):
        rows = read_csv(tmp_path / "panel" / "forms" / f"{reader}.csv")
        orders[reader] = [row["order"] for row in rows]
    assert set(orders["h1"]) == {"RC", "CR"}
    assert orders["h1"] != orders["h2"]


def test_repeats_flagged_in_mapping(tmp_path: Path) -> None:
    panel_tables(tmp_path, n_pairs=10)
    counts = build_panel(tmp_path, readers=("h1",), repeat_ratio=0.1)
    assert counts["repeats"] == 1
    mapping = json.loads((tmp_path / "panel" / "mapping.json").read_text())
    repeats = [k for k, v in mapping["mapping"].items() if v["repeat"]]
    assert len(repeats) == 1
    rows = read_csv(tmp_path / "panel" / "forms" / "h1.csv")
    assert len(rows) == 11


def test_masking_logged_in_lineage(tmp_path: Path) -> None:
    panel_tables(tmp_path, n_pairs=2)
    counts = build_panel(
        tmp_path,
        readers=("h1",),
        repeat_ratio=0.0,
        mask_fn=lambda text: (text.replace("Qwen", "[masked]"), True),
    )
    assert counts["masked"] == 2
    lineage = read_jsonl(tmp_path / "lineage.jsonl")
    assert len(lineage) == 2
    assert all(row["operation"] == "mask" for row in lineage)
    assert all("compromised_blinding" in row["flags"] for row in lineage)
    rows = read_csv(tmp_path / "panel" / "forms" / "h1.csv")
    assert all("Qwen" not in row["text_a"] and "Qwen" not in row["text_b"] for row in rows)


def test_ingest_writes_human_rows(tmp_path: Path) -> None:
    panel_tables(tmp_path, n_pairs=2)
    build_panel(tmp_path, readers=("h1", "h2"), repeat_ratio=0.0)
    for reader in ("h1", "h2"):
        path = tmp_path / "panel" / "forms" / f"{reader}.csv"
        rows = read_csv(path)
        for row in rows:
            row["score"] = "7"
            row["reason"] = "complete"
            row["omissions"] = "quote one | quote two"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        counts = ingest_panel(tmp_path, reader, path)
        assert counts["added"] == 2
    reviews = read_jsonl(tmp_path / "reviews.jsonl")
    humans = [r for r in reviews if r["kind"] == "human"]
    assert len(humans) == 4
    assert {r["reviewer_id"] for r in humans} == {"h1", "h2"}
    assert all(r["view"] == 0 and r["status"] == "ok" and r["score"] == 7 for r in humans)
    assert all(len(r["evidence"]) == 2 for r in humans)


def test_ingest_idempotent_and_rejects_changes(tmp_path: Path) -> None:
    panel_tables(tmp_path, n_pairs=1)
    build_panel(tmp_path, readers=("h1",), repeat_ratio=0.0)
    path = tmp_path / "panel" / "forms" / "h1.csv"
    rows = read_csv(path)
    rows[0]["score"] = "5"
    rows[0]["reason"] = "ok"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    assert ingest_panel(tmp_path, "h1", path)["added"] == 1
    assert ingest_panel(tmp_path, "h1", path)["skipped"] == 1
    rows[0]["score"] = "6"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(IntegrityError):
        ingest_panel(tmp_path, "h1", path)


def test_ingest_validation(tmp_path: Path) -> None:
    panel_tables(tmp_path, n_pairs=1)
    build_panel(tmp_path, readers=("h1",), repeat_ratio=0.0)
    path = tmp_path / "panel" / "forms" / "h1.csv"
    rows = read_csv(path)
    rows[0]["score"] = "11"
    rows[0]["reason"] = "ok"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(InvalidInputError, match="outside 0..10"):
        ingest_panel(tmp_path, "h1", path)
    rows[0]["score"] = "7"
    rows[0]["reason"] = "   "
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(InvalidInputError, match="empty reason"):
        ingest_panel(tmp_path, "h1", path)


def test_repeat_rows_get_view_99(tmp_path: Path) -> None:
    panel_tables(tmp_path, n_pairs=10)
    build_panel(tmp_path, readers=("h1",), repeat_ratio=0.1)
    path = tmp_path / "panel" / "forms" / "h1.csv"
    rows = read_csv(path)
    for row in rows:
        row["score"] = "6"
        row["reason"] = "ok"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    counts = ingest_panel(tmp_path, "h1", path)
    assert counts["added"] == 11
    assert counts["repeats"] == 1
    reviews = read_jsonl(tmp_path / "reviews.jsonl")
    assert {r["view"] for r in reviews} == {0, 99}


def test_wrong_reader_rejected(tmp_path: Path) -> None:
    panel_tables(tmp_path, n_pairs=1)
    build_panel(tmp_path, readers=("h1", "h2"), repeat_ratio=0.0)
    path = tmp_path / "panel" / "forms" / "h1.csv"
    rows = read_csv(path)
    rows[0]["score"] = "7"
    rows[0]["reason"] = "ok"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(InvalidInputError, match="belongs to reader"):
        ingest_panel(tmp_path, "h2", path)


def test_review_id_formula(tmp_path: Path) -> None:
    panel_tables(tmp_path, n_pairs=1)
    build_panel(tmp_path, readers=("h1",), repeat_ratio=0.0)
    path = tmp_path / "panel" / "forms" / "h1.csv"
    rows = read_csv(path)
    rows[0]["score"] = "8"
    rows[0]["reason"] = "fine"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    ingest_panel(tmp_path, "h1", path)
    reviews = read_jsonl(tmp_path / "reviews.jsonl")
    expected = canonical_sha256(
        ["review", "p0", "h1", "human", "core", rows[0]["order"]]
    )
    assert reviews[0]["review_id"] == expected
