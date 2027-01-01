"""H10-D6a milestone 2: run --stage dispatch, resume and live gating."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from itersum.evaluation.h10.errors import BudgetError, IntegrityError, InvalidInputError
from itersum.evaluation.h10.providers import FakeProvider
from itersum.evaluation.h10.run import bin_budgets, run_stage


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


def manifest(tmp_path: Path, artifacts: list[dict[str, str]]) -> dict[str, Any]:
    return {
        "schema": "H10.1",
        "run_id": "pilot-test",
        "phase": "pilot",
        "seed": 42,
        "cutoff_utc": "2027-01-01T00:00:00Z",
        "git_commit": "0" * 40,
        "patch_sha256": "0" * 64,
        "lock_sha256": "0" * 64,
        "protocol_sha256": "0" * 64,
        "prompts_sha256": "0" * 64,
        "source_registry_sha256": "0" * 64,
        "split_sha256": None,
        "models": [
            {
                "role": "generator",
                "family": "qwen",
                "id": "Qwen/Qwen3-8B",
                "provider": "cascade",
                "context_cap": 131072,
                "output_cap": 8192,
                "price": 0.0,
            }
        ],
        "software": {"python": "3.12"},
        "hardware": {"gpu": "none"},
        "budget": {
            "currency": "rub",
            "ceiling": 1000.0,
            "input_token_cap": 100000,
            "output_token_cap": 100000,
            "gpu_hours": 0,
            "reader_hours": 0,
            "memory_cap": None,
            "latency_cap": None,
            "concurrency": 1,
        },
        "approval": {
            "owners": ["lead"],
            "date": "2027-01-01",
            "permitted": ["generate"],
            "protocol_digest": "0" * 64,
            "authorization": "test",
        },
        "analysis": {
            "languages": ["en", "ru"],
            "tasks": ["grounded_qa"],
            "boundaries": [512, 1024, 2048, 4096, 8192],
            "eligibility": "both sides above 512 tokens",
            "delta": 0.02,
            "epsilon": 0.02,
            "models": ["gte:8:full", "mnli:19:window"],
            "modes": ["full", "window", "prefix"],
            "tie": "lower_p95_then_peak_then_lexicographic",
            "resamples": 10000,
            "reduced": False,
        },
        "artifacts": artifacts,
    }


def write_manifest(tmp_path: Path, data: dict[str, Any]) -> Path:
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path


REGISTER_ROW = {
    "locator": "unused",
    "dataset": "wiki",
    "revision": "r1",
    "language": "ru",
    "license": "CC BY-SA 4.0",
    "attribution": "Wikipedia",
    "use_ok": True,
    "send_ok": True,
    "redistribute_ok": True,
    "reviewer": "curator",
    "review_ref": "r1",
    "retrieved_utc": "2027-01-01T00:00:00Z",
    "qid": "Q1",
}


def test_sources_end_to_end(tmp_path: Path) -> None:
    locator = tmp_path / "doc.txt"
    locator.write_text("Текст документа.", encoding="utf-8")
    write_jsonl(tmp_path, "register.jsonl", [dict(REGISTER_ROW, locator=str(locator))])
    data = manifest(tmp_path, [{"path": "register.jsonl", "type": "register"}])
    path = write_manifest(tmp_path, data)
    code = run_stage(data, path, "sources")
    assert code == 0
    sources = read_jsonl(tmp_path / "sources.jsonl")
    assert len(sources) == 1
    assert sources[0]["clean_sha256"] == sha256("Текст документа.")


def test_split_end_to_end(tmp_path: Path) -> None:
    sources = [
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
            "qid": "Q1",
        }
    ]
    (tmp_path / "s1.txt").write_text("alpha", encoding="utf-8")
    write_jsonl(tmp_path, "sources.jsonl", sources)
    data = manifest(tmp_path, [{"path": "sources.jsonl", "type": "sources"}])
    data["phase"] = "pilot"
    path = write_manifest(tmp_path, data)
    assert run_stage(data, path, "split") == 0
    splits = read_jsonl(tmp_path / "split.jsonl")
    assert splits[0]["split"] == "pilot"


def test_generate_with_factory(tmp_path: Path) -> None:
    tasks = [
        {
            "task_id": "t1",
            "track": "A",
            "task": "grounded_qa",
            "language": "en",
            "domain": "science",
            "topic_id": "top1",
            "group_id": "g1",
            "split": "development",
            "instruction": "Answer.",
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
            "text": "Reference.",
            "sha256": sha256("Reference."),
            "sections": [],
            "lengths": {},
        }
    ]
    prompts = {"generator": {"en": "System", "ru": "System"}}
    write_jsonl(tmp_path, "tasks.jsonl", tasks)
    write_jsonl(tmp_path, "texts.jsonl", texts)
    (tmp_path / "prompts.json").write_text(
        json.dumps(prompts, ensure_ascii=False), encoding="utf-8"
    )
    data = manifest(
        tmp_path,
        [
            {"path": "tasks.jsonl", "type": "tasks"},
            {"path": "texts.jsonl", "type": "texts"},
            {"path": "prompts.json", "type": "prompts"},
        ],
    )
    path = write_manifest(tmp_path, data)

    def factory(entry: dict[str, Any]) -> FakeProvider:
        return FakeProvider(
            role=entry["role"], family=entry["family"], name=entry["id"], seed=42
        )

    assert (
        run_stage(
            data,
            path,
            "generate",
            resume=False,
            live=False,
            provider_factory=factory,
        )
        == 0
    )
    pairs = read_jsonl(tmp_path / "pairs.jsonl")
    assert len(pairs) == 1
    assert pairs[0]["status"] == "ok"


def test_unknown_stage_is_invalid_input(tmp_path: Path) -> None:
    data = manifest(tmp_path, [])
    path = write_manifest(tmp_path, data)
    with pytest.raises(InvalidInputError):
        run_stage(data, path, "bogus")


def test_live_gate_blocks_without_adapter(tmp_path: Path) -> None:
    data = manifest(tmp_path, [])
    path = write_manifest(tmp_path, data)
    with pytest.raises(BudgetError):
        run_stage(data, path, "generate", resume=False, live=True)


def test_offline_generate_without_factory_is_invalid(tmp_path: Path) -> None:
    data = manifest(tmp_path, [])
    path = write_manifest(tmp_path, data)
    with pytest.raises(InvalidInputError):
        run_stage(data, path, "generate", resume=False, live=False)


def test_resume_state_rejects_changed_manifest(tmp_path: Path) -> None:
    locator = tmp_path / "doc.txt"
    locator.write_text("Текст документа.", encoding="utf-8")
    write_jsonl(tmp_path, "register.jsonl", [dict(REGISTER_ROW, locator=str(locator))])
    data = manifest(tmp_path, [{"path": "register.jsonl", "type": "register"}])
    path = write_manifest(tmp_path, data)
    assert run_stage(data, path, "sources") == 0
    assert run_stage(data, path, "sources", resume=True) == 0
    data["cutoff_utc"] = "2027-01-02T00:00:00Z"
    path = write_manifest(tmp_path, data)
    with pytest.raises(IntegrityError):
        run_stage(data, path, "sources", resume=True)


def test_bin_budgets_fixed_d6a_values() -> None:
    budgets = bin_budgets({"boundaries": [512, 1024, 2048, 4096, 8192]})
    assert budgets == {
        "1-512": 1024,
        "513-1024": 2048,
        "1025-2048": 4096,
        "2049-4096": 8192,
        "4097-8192": 12288,
    }


def test_cli_run_sources_offline(tmp_path: Path) -> None:
    locator = tmp_path / "doc.txt"
    locator.write_text("Текст документа.", encoding="utf-8")
    write_jsonl(tmp_path, "register.jsonl", [dict(REGISTER_ROW, locator=str(locator))])
    data = manifest(tmp_path, [{"path": "register.jsonl", "type": "register"}])
    path = write_manifest(tmp_path, data)
    script = Path(__file__).resolve().parents[3] / "scripts" / "h10.py"
    result = subprocess.run(
        [sys.executable, str(script), "run", "--manifest", str(path), "--stage", "sources"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0
    assert (tmp_path / "sources.jsonl").exists()


def test_cli_run_live_exits_three(tmp_path: Path) -> None:
    data = manifest(tmp_path, [])
    path = write_manifest(tmp_path, data)
    script = Path(__file__).resolve().parents[3] / "scripts" / "h10.py"
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "run",
            "--manifest",
            str(path),
            "--stage",
            "generate",
            "--live",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 3


def test_cli_run_unknown_stage_exits_two(tmp_path: Path) -> None:
    data = manifest(tmp_path, [])
    path = write_manifest(tmp_path, data)
    script = Path(__file__).resolve().parents[3] / "scripts" / "h10.py"
    result = subprocess.run(
        [sys.executable, str(script), "run", "--manifest", str(path), "--stage", "bogus"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 2
