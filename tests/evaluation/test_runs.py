"""E1-D7 tests: run manifests, resume safety and artifact sealing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from itersum.evaluation import runs


def manifest(**overrides: object) -> runs.RunManifest:
    values: dict[str, object] = {
        "run_id": "run-1",
        "kind": "pilot",
        "task": "en-ladder",
        "language": "en",
        "git_revision": "abc1234",
        "created_at": "2026-12-30T00:00:00+00:00",
        "input_sha256": "deadbeef",
        "config": {"max_input_tokens": 16384},
        "metric_names": ("bertscore", "rouge-2"),
        "metrics_hash": "hash-1",
        "expected_ids": ("d1", "d2"),
    }
    values.update(overrides)
    return runs.RunManifest(**values)  # type: ignore[arg-type]


def test_manifest_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    runs.save_manifest(manifest(), path)
    loaded = runs.load_manifest(path)
    assert loaded == manifest()
    assert loaded.metric_names == ("bertscore", "rouge-2")
    assert loaded.expected_ids == ("d1", "d2")


def test_manifest_invalid_file_raises(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="manifest"):
        runs.load_manifest(path)


def test_resume_requires_matching_input_and_config() -> None:
    m = manifest()
    runs.assert_resumable(m, "deadbeef", {"max_input_tokens": 16384})
    with pytest.raises(ValueError, match="input changed"):
        runs.assert_resumable(m, "other", {"max_input_tokens": 16384})
    with pytest.raises(ValueError, match="config changed"):
        runs.assert_resumable(m, "deadbeef", {"max_input_tokens": 8192})


def test_seal_manifest_records_artifact_hashes(tmp_path: Path) -> None:
    artifact = tmp_path / "rows.jsonl"
    artifact.write_text("a\n", encoding="utf-8")
    sealed = runs.seal_manifest(manifest(), {"rows": artifact})
    import hashlib

    assert sealed.artifacts == {"rows": hashlib.sha256(b"a\n").hexdigest()}
    assert sealed.artifacts["rows"] == runs.sha256_file(artifact)
    missing = runs.seal_manifest(manifest(), {"rows": tmp_path / "absent.json"})
    assert missing.artifacts == {"rows": ""}


def test_completed_keys(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    assert runs.completed_keys(path) == set()
    for payload in (
        {"id": "d1", "method": "baseline"},
        {"id": "d1", "method": "itersum"},
        {"id": "d2", "method": "baseline"},
    ):
        runs.append_jsonl(path, dict(payload))
    assert runs.completed_keys(path) == {
        ("d1", "baseline"),
        ("d1", "itersum"),
        ("d2", "baseline"),
    }


def test_completed_keys_skip_error_rows(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    runs.append_jsonl(path, {"id": "d1", "method": "itersum", "error": "boom"})
    runs.append_jsonl(path, {"id": "d1", "method": "baseline"})
    assert runs.completed_keys(path) == {("d1", "baseline")}


def test_append_jsonl_flushes_each_line(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    runs.append_jsonl(path, {"id": "a", "method": "itersum"})
    content = path.read_text(encoding="utf-8")
    assert json.loads(content.strip()) == {"id": "a", "method": "itersum"}
