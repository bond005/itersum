"""Shared builders for H10 offline tests (D6a milestone 1)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
FIXTURE_PATH = REPO / "specifications" / "H10-example.json"


def valid_manifest() -> dict[str, Any]:
    """Минимально корректный манифест H10.1 для автономных тестов."""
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
                "provider": "local",
                "context_cap": 131072,
                "output_cap": 8192,
                "price": 0.0,
            }
        ],
        "software": {"python": "3.12"},
        "hardware": {"gpu": "none"},
        "budget": {
            "currency": "usd",
            "ceiling": 0.0,
            "input_token_cap": 1000,
            "output_token_cap": 1000,
            "gpu_hours": 0,
            "reader_hours": 0,
            "memory_cap": None,
            "latency_cap": None,
            "concurrency": 1,
        },
        "approval": {
            "owners": ["lead"],
            "date": "2027-01-01",
            "permitted": [],
            "protocol_digest": "0" * 64,
            "authorization": "",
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
        "artifacts": [],
    }


def write_jsonl(tmp_path: Path, name: str, rows: list[dict[str, Any]]) -> Path:
    """Записать JSONL-таблицу; по одной записи в строке, LF, UTF-8."""
    path = tmp_path / name
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    path.write_text(text, encoding="utf-8")
    return path


def write_manifest(tmp_path: Path, manifest: dict[str, object]) -> Path:
    """Записать манифест в каталог прогона."""
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path


def select_tables(tmp_path: Path) -> tuple[dict[str, object], Path]:
    """Мини-таблицы A-трека: 2 задания, 2 пары, 3 конфигурации оценок."""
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
            "instruction": "Q1",
            "evidence_ids": [],
            "reference_id": "r1",
            "target_bin": "long",
            "provenance": "expert",
            "reserved": False,
        },
        {
            "task_id": "t2",
            "track": "A",
            "task": "grounded_qa",
            "language": "en",
            "domain": "science",
            "topic_id": "top1",
            "group_id": "g1",
            "split": "development",
            "instruction": "Q2",
            "evidence_ids": [],
            "reference_id": "r2",
            "target_bin": "long",
            "provenance": "expert",
            "reserved": False,
        },
    ]
    pairs = [
        {
            "pair_id": "p1",
            "task_id": "t1",
            "candidate_id": "c1",
            "origin": "qwen",
            "variant": "core",
            "bin_ref": "long",
            "bin_cand": "long",
            "status": "ok",
        },
        {
            "pair_id": "p2",
            "task_id": "t2",
            "candidate_id": "c2",
            "origin": "qwen",
            "variant": "core",
            "bin_ref": "long",
            "bin_cand": "long",
            "status": "ok",
        },
    ]
    labels = [
        {"item_id": "p1", "quality": 0.0, "n_valid": 2, "status": "ok"},
        {"item_id": "p2", "quality": 1.0, "n_valid": 2, "status": "ok"},
    ]
    texts = [
        {
            "text_id": "r1",
            "source_ids": [],
            "language": "en",
            "role": "reference",
            "text": "reference one",
            "sha256": "0" * 64,
            "sections": [],
            "lengths": {},
        },
        {
            "text_id": "c1",
            "source_ids": [],
            "language": "en",
            "role": "candidate",
            "text": "candidate one",
            "sha256": "0" * 64,
            "sections": [],
            "lengths": {},
        },
        {
            "text_id": "r2",
            "source_ids": [],
            "language": "en",
            "role": "reference",
            "text": "reference two",
            "sha256": "0" * 64,
            "sections": [],
            "lengths": {},
        },
        {
            "text_id": "c2",
            "source_ids": [],
            "language": "en",
            "role": "candidate",
            "text": "candidate two",
            "sha256": "0" * 64,
            "sections": [],
            "lengths": {},
        },
    ]
    gte_rev = "9bbca17d9273fd0d03d5725c7a4b0f6b45142062"
    mnli_rev = "2a8f12d27941090092df78e4ba6f0928eb5eac98"
    mbert_rev = "3f076fdb1ab68d5b2880cb87a0886f315b8146f8"
    scores = [
        {
            "pair_id": "p1",
            "model": "Alibaba-NLP/gte-multilingual-base",
            "revision": gte_rev,
            "layer": 8,
            "mode": "full",
            "f1": 0.1,
            "status": "ok",
        },
        {
            "pair_id": "p2",
            "model": "Alibaba-NLP/gte-multilingual-base",
            "revision": gte_rev,
            "layer": 8,
            "mode": "full",
            "f1": 0.9,
            "status": "ok",
        },
        {
            "pair_id": "p1",
            "model": "FacebookAI/roberta-large-mnli",
            "revision": mnli_rev,
            "layer": 19,
            "mode": "window",
            "f1": 0.8,
            "status": "ok",
        },
        {
            "pair_id": "p2",
            "model": "FacebookAI/roberta-large-mnli",
            "revision": mnli_rev,
            "layer": 19,
            "mode": "window",
            "f1": 0.6,
            "status": "ok",
        },
        {
            "pair_id": "p1",
            "model": "bert-base-multilingual-cased",
            "revision": mbert_rev,
            "layer": 9,
            "mode": "window",
            "f1": 0.4,
            "status": "ok",
        },
        {
            "pair_id": "p2",
            "model": "bert-base-multilingual-cased",
            "revision": mbert_rev,
            "layer": 9,
            "mode": "window",
            "f1": 0.4,
            "status": "ok",
        },
    ]
    manifest = valid_manifest()
    manifest["artifacts"] = [
        {"path": "tasks", "type": "tasks", "stage": "split"},
        {"path": "pairs", "type": "pairs", "stage": "generate"},
        {"path": "labels", "type": "labels", "stage": "aggregate"},
        {"path": "texts", "type": "texts", "stage": "sources"},
        {"path": "scores", "type": "scores", "stage": "score"},
    ]
    write_jsonl(tmp_path, "tasks", tasks)
    write_jsonl(tmp_path, "pairs", pairs)
    write_jsonl(tmp_path, "labels", labels)
    write_jsonl(tmp_path, "texts", texts)
    write_jsonl(tmp_path, "scores", scores)
    path = write_manifest(tmp_path, manifest)
    return manifest, path
