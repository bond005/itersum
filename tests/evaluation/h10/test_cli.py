"""H10-D6a: scripts/h10.py CLI, offline and exit codes."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from tests.evaluation.h10.conftest import (
    FIXTURE_PATH,
    REPO,
    select_tables,
    valid_manifest,
    write_manifest,
)

SCRIPT = REPO / "scripts" / "h10.py"


def run_cli(*args: str, tmp_path: Path | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO / "src")
    env["HTTP_PROXY"] = "http://127.0.0.1:9"
    env["HTTPS_PROXY"] = "http://127.0.0.1:9"
    env["ALL_PROXY"] = "http://127.0.0.1:9"
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path or REPO,
    )


def test_check_fixture_exits_zero_and_reports_match(tmp_path: Path) -> None:
    result = run_cli("check", "--fixture", str(FIXTURE_PATH), "--offline")
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["expected_match"] is True
    assert payload["contrasts"]["H1"] == pytest.approx(-2.0, abs=1e-10)


def test_check_fixture_with_live_is_invalid(tmp_path: Path) -> None:
    result = run_cli("check", "--fixture", str(FIXTURE_PATH), "--live")
    assert result.returncode == 2
    assert "offline" in result.stderr.lower()


def test_select_requires_manifest_not_fixture(tmp_path: Path) -> None:
    result = run_cli("select", "--fixture", str(FIXTURE_PATH))
    assert result.returncode == 2


def test_run_stage_pending_exits_2(tmp_path: Path) -> None:
    manifest = write_manifest(tmp_path, valid_manifest())
    result = run_cli(
        "run", "--manifest", str(manifest), "--stage", "sources", "--resume"
    )
    assert result.returncode == 2
    assert "pending" in result.stderr.lower()


def test_check_manifest_invalid_exits_2(tmp_path: Path) -> None:
    manifest_data = valid_manifest()
    manifest_data["extra"] = True
    manifest = write_manifest(tmp_path, manifest_data)
    result = run_cli("check", "--manifest", str(manifest), "--offline")
    assert result.returncode == 2
    payload = json.loads(result.stdout)
    assert payload["status"] == "invalid"


def test_check_manifest_ok_exits_0_and_writes_check_json(tmp_path: Path) -> None:
    manifest = write_manifest(tmp_path, valid_manifest())
    out = tmp_path / "check.json"
    result = run_cli("check", "--manifest", str(manifest), "--out", str(out))
    assert result.returncode == 0, result.stderr
    assert json.loads(out.read_text(encoding="utf-8"))["status"] == "ok"


def test_check_manifest_missing_file_exits_2(tmp_path: Path) -> None:
    result = run_cli("check", "--manifest", str(tmp_path / "absent.json"), "--offline")
    assert result.returncode == 2
    assert "error" in result.stderr.lower()


def test_select_with_live_exits_2(tmp_path: Path) -> None:
    manifest = write_manifest(tmp_path, valid_manifest())
    result = run_cli(
        "select", "--manifest", str(manifest), "--language", "en",
        "--task", "grounded_qa", "--bin", "long", "--live",
    )
    assert result.returncode == 2
    assert "offline" in result.stderr.lower() or "live" in result.stderr.lower()


def test_select_duplicate_score_exits_4(tmp_path: Path) -> None:
    tmp = tmp_path / "dup"
    tmp.mkdir()
    _, manifest_path = select_tables(tmp)
    scores_path = tmp / "scores"
    lines = scores_path.read_text(encoding="utf-8").splitlines()
    scores_path.write_text("\n".join(lines + lines[:1]) + "\n", encoding="utf-8")
    result = run_cli(
        "select", "--manifest", str(manifest_path), "--language", "en",
        "--task", "grounded_qa", "--bin", "long", "--offline",
    )
    assert result.returncode == 4
    assert "duplicate" in result.stderr.lower()


def test_no_heavy_imports_in_fresh_process() -> None:
    code = (
        "import runpy, sys; "
        "runpy.run_path('scripts/h10.py', run_name='h10_cli'); "
        "print('torch' in sys.modules, 'transformers' in sys.modules)"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO / "src")
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        cwd=REPO,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False False"
