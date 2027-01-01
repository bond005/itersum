"""H10-D6a milestone 4: export and verify stages (stages_release).

Офлайн-тесты: проекции D6c (A/B, C, очищенные тексты и метрики), солёные
детерминированные псевдонимы рецензентов, подавление текстов по
``redistribute_ok``, карточки EN/RU, хеши файлов, сверка release.yaml без
предупреждений, повтор подбора без моделей (совпадение ID и чисел в пределах
1e−10), сверка статусов и пропуск выборки F1 без ``--live``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from itersum.evaluation.h10.errors import IntegrityError, InvalidInputError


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


def manifest_data(permitted: list[str]) -> dict[str, Any]:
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
        "models": [],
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
            "permitted": permitted,
            "protocol_digest": "0" * 64,
            "authorization": "test",
        },
        "analysis": {
            "languages": ["en"],
            "tasks": ["grounded_qa"],
            "boundaries": [512, 1024, 2048, 4096, 8192],
            "eligibility": "long",
            "delta": 0.02,
            "epsilon": 0.02,
            "models": ["gte:8:full", "mbert:9:window"],
            "modes": ["full", "window", "prefix"],
            "tie": "latency",
            "resamples": 10000,
            "reduced": False,
        },
        "artifacts": [],
    }


def scene(tmp_path: Path) -> dict[str, Path]:
    write_jsonl(
        tmp_path,
        "split.jsonl",
        [
            {"group_id": "g1", "split": "development", "reserved": False, "source_ids": ["s1"]},
            {"group_id": "g2", "split": "test", "reserved": False, "source_ids": ["s2"]},
        ],
    )
    write_jsonl(
        tmp_path,
        "tasks.jsonl",
        [
            {
                "task_id": f"t{i}",
                "track": "A",
                "task": "grounded_qa",
                "language": "en",
                "domain": "tech",
                "topic_id": f"top{i}",
                "group_id": "g1",
                "split": "development",
                "instruction": "Q",
                "evidence_ids": ["src1"],
                "reference_id": f"ref{i}",
                "target_bin": "long",
                "provenance": "expert",
                "reserved": False,
            }
            for i in range(1, 4)
        ]
        + [
            {
                "task_id": "t4",
                "track": "A",
                "task": "grounded_qa",
                "language": "en",
                "domain": "tech",
                "topic_id": "top4",
                "group_id": "g2",
                "split": "test",
                "instruction": "Q",
                "evidence_ids": ["src2"],
                "reference_id": "ref4",
                "target_bin": "long",
                "provenance": "expert",
                "reserved": False,
            }
        ],
    )
    write_jsonl(
        tmp_path,
        "pairs.jsonl",
        [
            {
                "pair_id": f"p{i}",
                "task_id": f"t{i}",
                "candidate_id": f"cand{i}",
                "origin": "qwen",
                "variant": "core",
                "bin_ref": "long",
                "bin_cand": "long",
                "status": "ok",
            }
            for i in range(1, 5)
        ],
    )
    write_jsonl(
        tmp_path,
        "labels.jsonl",
        [
            {
                "item_id": f"p{i}",
                "quality": 0.5 + 0.1 * i,
                "n_valid": 6,
                "status": "ok",
            }
            for i in range(1, 5)
        ],
    )
    write_jsonl(tmp_path, "comparisons.jsonl", [])
    write_jsonl(
        tmp_path,
        "texts.jsonl",
        [
            {
                "text_id": f"ref{i}",
                "source_ids": ["s1" if i < 4 else "s2"],
                "language": "en",
                "role": "reference",
                "text": f"Reference number {i} with words.",
                "sha256": "0" * 64,
                "sections": [],
                "lengths": {"chars": 24},
            }
            for i in range(1, 5)
        ]
        + [
            {
                "text_id": f"cand{i}",
                "source_ids": [],
                "language": "en",
                "role": "candidate",
                "text": f"Candidate number {i} with words.",
                "sha256": "0" * 64,
                "sections": [],
                "lengths": {"chars": 24},
            }
            for i in range(1, 5)
        ],
    )
    write_jsonl(
        tmp_path,
        "sources.jsonl",
        [
            {
                "source_id": "s1",
                "dataset": "wiki",
                "revision": "r1",
                "locator": "unused",
                "retrieved_utc": "2027-01-01T00:00:00Z",
                "language": "en",
                "license": "CC",
                "attribution": "a",
                "use_ok": True,
                "send_ok": True,
                "redistribute_ok": False,
                "reviewer": "r",
                "review_ref": "r1",
                "raw_sha256": "0" * 64,
                "clean_sha256": "0" * 64,
            },
            {
                "source_id": "s2",
                "dataset": "wiki",
                "revision": "r1",
                "locator": "unused",
                "retrieved_utc": "2027-01-01T00:00:00Z",
                "language": "en",
                "license": "CC",
                "attribution": "a",
                "use_ok": True,
                "send_ok": True,
                "redistribute_ok": True,
                "reviewer": "r",
                "review_ref": "r1",
                "raw_sha256": "0" * 64,
                "clean_sha256": "0" * 64,
            },
        ],
    )
    write_jsonl(
        tmp_path,
        "reviews.jsonl",
        [
            {
                "review_id": "r1",
                "item_id": "p1",
                "reviewer_id": "reader-alice",
                "kind": "human",
                "view": 0,
                "order": "RC",
                "score": 8,
                "status": "ok",
            }
        ],
    )
    import pandas as pd

    scores = []
    for i in range(1, 5):
        scores.append(
            {
                "pair_id": f"p{i}",
                "model": "Alibaba-NLP/gte-multilingual-base",
                "revision": "9bbca17d9273fd0d03d5725c7a4b0f6b45142062",
                "layer": 8,
                "mode": "full",
                "f1": 0.5 + 0.1 * i,
                "status": "ok",
            }
        )
    for i, f1 in enumerate((0.5, 0.7, 0.6), 1):
        scores.append(
            {
                "pair_id": f"p{i}",
                "model": "bert-base-multilingual-cased",
                "revision": "3f076fdb1ab68d5b2880cb87a0886f315b8146f8",
                "layer": 9,
                "mode": "window",
                "f1": f1,
                "status": "ok",
            }
        )
    pd.DataFrame(scores).to_parquet(tmp_path / "scores.parquet", index=False)
    write_jsonl(
        tmp_path,
        "results.json",
        [
            {
                "schema": "H10.1",
                "run_id": "pilot-test",
                "freeze_digest": "0" * 64,
                "n_draws": 100,
                "rows": [],
            }
        ],
    )
    write_jsonl(
        tmp_path,
        "freeze.json",
        [
            {
                "schema": "H10.1",
                "run_id": "pilot-test",
                "digest": "0" * 64,
                "scheme": "hmac-sha256",
                "signature": "0" * 64,
                "signer": "custodian",
                "frozen_utc": "2027-01-01T00:00:00+00:00",
                "components": {},
            }
        ],
    )
    write_jsonl(
        tmp_path,
        "selection.json",
        [
            {
                "schema": "H10.1",
                "track": "A",
                "language": "en",
                "task": "grounded_qa",
                "bin": "long",
                "panel": "development",
                "target": "quality",
                "modern": "gte:8:full",
                "legacy": "mbert:9:window",
                "overall": "gte:8:full",
                "r": {"gte:8:full": 1.0, "mbert:9:window": 0.5},
                "undefined": [],
                "fixed": {},
                "panels": {},
                "leave_one_out": {},
                "n_pairs": 3,
                "n_groups": 1,
                "exclusions": 0,
                "input_sha256": "0" * 64,
            }
        ],
    )
    return {
        "split": tmp_path / "split.jsonl",
        "tasks": tmp_path / "tasks.jsonl",
        "pairs": tmp_path / "pairs.jsonl",
        "labels": tmp_path / "labels.jsonl",
        "comparisons": tmp_path / "comparisons.jsonl",
        "texts": tmp_path / "texts.jsonl",
        "sources": tmp_path / "sources.jsonl",
        "reviews": tmp_path / "reviews.jsonl",
        "scores": tmp_path / "scores.parquet",
        "results": tmp_path / "results.json",
        "freeze": tmp_path / "freeze.json",
        "selection": tmp_path / "selection.json",
    }


def export(tmp_path: Path, **kwargs: Any) -> dict[str, Any]:
    from itersum.evaluation.h10.stages_release import run_export

    files = scene(tmp_path)
    return run_export(
        manifest=kwargs.pop("manifest", manifest_data(["export"])),
        results=files["results"],
        freeze=files["freeze"],
        labels=files["labels"],
        pairs=files["pairs"],
        comparisons=files["comparisons"],
        tasks=files["tasks"],
        texts=files["texts"],
        sources=files["sources"],
        reviews=files["reviews"],
        scores=files["scores"],
        selection=files["selection"],
        run_root=tmp_path,
        run_id="pilot-test",
        pseudonym_salt=kwargs.pop("salt", "s" * 32),
        tag=kwargs.pop("tag", "H10-pilot-0"),
        citation=kwargs.pop("citation", "CITATION"),
        **kwargs,
    )


def test_export_requires_permission(tmp_path: Path) -> None:
    with pytest.raises(InvalidInputError, match="export"):
        export(tmp_path, manifest=manifest_data(["generate"]))


def test_export_writes_projections_and_release_manifest(tmp_path: Path) -> None:
    payload = export(tmp_path)
    release = tmp_path / "release"
    assert payload["tag"] == "H10-pilot-0"
    assert (release / "release.json").exists()
    manifest = json.loads((release / "release.json").read_text(encoding="utf-8"))
    assert manifest["schema"] == "H10.1"
    assert "ab.jsonl" in manifest["hashes"]
    assert "texts.jsonl" in manifest["hashes"]
    assert "DATASET_CARD.md" in manifest["hashes"]
    assert "DATASET_CARD_ru.md" in manifest["hashes"]
    ab = read_jsonl(release / "ab.jsonl")
    assert len(ab) == 4
    assert ab[0]["item_id"] == "p1"
    assert ab[0]["group_id"] == "g1"
    assert ab[0]["quality"] == 0.6


def test_export_suppresses_redistribute_denied_texts(tmp_path: Path) -> None:
    export(tmp_path)
    texts = read_jsonl(tmp_path / "release" / "texts.jsonl")
    by_id = {row["text_id"]: row for row in texts}
    assert "text" not in by_id["ref1"]  # redistribute_ok=false у s1
    assert by_id["ref1"]["reason"] == "redistribute_ok=false"
    assert "text" in by_id["ref4"]  # redistribute_ok=true у s2
    assert "text" in by_id["cand1"]  # кандидаты без источников не подавляются


def test_export_pseudonymizes_reviewers_deterministically(tmp_path: Path) -> None:
    export(tmp_path, salt="s" * 32)
    first = read_jsonl(tmp_path / "release" / "reviews.jsonl")
    export(tmp_path, salt="s" * 32)
    second = read_jsonl(tmp_path / "release" / "reviews.jsonl")
    assert first[0]["reviewer_id"] != "reader-alice"
    assert first == second
    assert first[0]["reviewer_id"].startswith("rev-")


def test_export_records_counts_for_reconciliation(tmp_path: Path) -> None:
    payload = export(tmp_path)
    counts = payload["counts"]
    assert counts["pairs"]["ok"] == 4
    assert counts["pairs"]["rows_in"] == 4
    assert counts["pairs"]["rows_in"] == sum(
        counts["pairs"][field] for field in ("ok", "excluded", "failed", "pending")
    )


def test_export_cards_mention_language_and_citation(tmp_path: Path) -> None:
    export(tmp_path)
    en = (tmp_path / "release" / "DATASET_CARD.md").read_text(encoding="utf-8")
    ru = (tmp_path / "release" / "DATASET_CARD_ru.md").read_text(encoding="utf-8")
    assert "CITATION" in en
    assert "CITATION" in ru
    assert "русский" in ru.lower()


def test_verify_hash_mismatch_is_integrity(tmp_path: Path) -> None:
    from itersum.evaluation.h10.stages_release import run_verify

    export(tmp_path)
    (tmp_path / "release" / "ab.jsonl").write_text(
        '{"item_id": "p1", "tampered": true}\n', encoding="utf-8"
    )
    with pytest.raises(IntegrityError, match="hash"):
        run_verify(release_dir=tmp_path / "release", run_root=tmp_path, run_id="pilot-test")


def test_verify_replays_selection_within_tolerance(tmp_path: Path) -> None:
    from itersum.evaluation.h10.stages_release import run_verify

    export(tmp_path)
    payload = run_verify(release_dir=tmp_path / "release", run_root=tmp_path, run_id="pilot-test")
    assert payload["checks"]["selection_replay"]["pass"] is True
    replay = payload["checks"]["selection_replay"]
    assert replay["modern"] == "gte:8:full"
    assert replay["legacy"] == "mbert:9:window"
    assert payload["checks"]["yaml"]["pass"] is True
    assert payload["checks"]["reconciliation"]["pass"] is True
    assert payload["checks"]["f1_sample"]["status"] == "skipped"


def test_verify_f1_sample_skipped_without_live(tmp_path: Path) -> None:
    from itersum.evaluation.h10.stages_release import run_verify

    export(tmp_path)
    payload = run_verify(release_dir=tmp_path / "release", run_root=tmp_path, run_id="pilot-test")
    assert payload["checks"]["f1_sample"]["status"] == "skipped"
    assert payload["pass"] is True


def test_export_salt_from_env(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setenv("H10_PSEUDONYM_SALT", "e" * 32)
    files = scene(tmp_path)
    from itersum.evaluation.h10.stages_release import run_export

    payload = run_export(
        manifest=manifest_data(["export"]),
        results=files["results"],
        freeze=files["freeze"],
        labels=files["labels"],
        pairs=files["pairs"],
        comparisons=files["comparisons"],
        tasks=files["tasks"],
        texts=files["texts"],
        sources=files["sources"],
        reviews=files["reviews"],
        scores=files["scores"],
        selection=files["selection"],
        run_root=tmp_path,
        run_id="pilot-test",
        tag="t",
    )
    assert payload["tag"] == "t"
    reviews = read_jsonl(tmp_path / "release" / "reviews.jsonl")
    assert reviews[0]["reviewer_id"].startswith("rev-")


def test_export_rejects_short_salt(tmp_path: Path) -> None:
    with pytest.raises(InvalidInputError, match="salt"):
        export(tmp_path, salt="short")


def test_export_emits_c_projections(tmp_path: Path) -> None:
    files = scene(tmp_path)
    write_jsonl(
        tmp_path,
        "comparisons.jsonl",
        [
            {
                "comparison_id": "c1",
                "task_id": "t1",
                "left_pair": "p1",
                "right_pair": "p2",
                "stratum": "easy",
            }
        ],
    )
    write_jsonl(
        tmp_path,
        "labels.jsonl",
        [
            {"item_id": "p1", "quality": 0.6, "n_valid": 6, "status": "ok"},
            {"item_id": "p2", "quality": 0.7, "n_valid": 6, "status": "ok"},
            {"item_id": "p3", "quality": 0.8, "n_valid": 6, "status": "ok"},
            {"item_id": "p4", "quality": 0.9, "n_valid": 6, "status": "ok"},
            {"item_id": "c1", "choice": "left", "n_valid": 4, "status": "ok"},
        ],
    )
    from itersum.evaluation.h10.stages_release import run_export

    run_export(
        manifest=manifest_data(["export"]),
        results=files["results"],
        freeze=files["freeze"],
        labels=files["labels"],
        pairs=files["pairs"],
        comparisons=files["comparisons"],
        tasks=files["tasks"],
        texts=files["texts"],
        sources=files["sources"],
        reviews=files["reviews"],
        scores=files["scores"],
        selection=files["selection"],
        run_root=tmp_path,
        run_id="pilot-test",
        pseudonym_salt="s" * 32,
    )
    c_rows = read_jsonl(tmp_path / "release" / "c.jsonl")
    assert len(c_rows) == 1
    assert c_rows[0]["comparison_id"] == "c1"
    assert c_rows[0]["choice"] == "left"
    assert c_rows[0]["anchor"] == "ref1"
    assert c_rows[0]["left"] == "cand1"


def test_verify_yaml_failure_detected(tmp_path: Path) -> None:
    from itersum.evaluation.h10.stages_release import run_verify

    export(tmp_path)
    (tmp_path / "release" / "release.yaml").write_text(": : bad yaml", encoding="utf-8")
    with pytest.raises(IntegrityError, match="yaml"):
        run_verify(release_dir=tmp_path / "release", run_root=tmp_path, run_id="pilot-test")
    verification = json.loads((tmp_path / "verification.json").read_text(encoding="utf-8"))
    assert verification["checks"]["yaml"]["pass"] is False


def test_verify_reconciliation_failure_detected(tmp_path: Path) -> None:
    from itersum.evaluation.h10.stages_release import run_verify

    export(tmp_path)
    release_manifest = json.loads(
        (tmp_path / "release" / "release.json").read_text(encoding="utf-8")
    )
    release_manifest["counts"]["pairs"]["rows_in"] = 99
    (tmp_path / "release" / "release.json").write_text(
        json.dumps(release_manifest, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    # Хеши теперь не сходятся — правки манифеста выпуска требуют перевыпуска.
    with pytest.raises(IntegrityError):
        run_verify(release_dir=tmp_path / "release", run_root=tmp_path, run_id="pilot-test")


def test_verify_replay_failure_detected(tmp_path: Path) -> None:
    from itersum.evaluation.h10.stages_release import run_verify

    export(tmp_path)
    # Правка замороженного выбора в манифесте выпуска: повтор подбора
    # расходится с опубликованным r, при этом хеши файлов не затронуты.
    release_manifest = json.loads(
        (tmp_path / "release" / "release.json").read_text(encoding="utf-8")
    )
    release_manifest["selection"]["r"]["gte:8:full"] = 0.123
    (tmp_path / "release" / "release.json").write_text(
        json.dumps(release_manifest, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    with pytest.raises(IntegrityError, match="selection_replay"):
        run_verify(release_dir=tmp_path / "release", run_root=tmp_path, run_id="pilot-test")


def test_verify_f1_sample_with_fake_adapters_detects_mismatch(tmp_path: Path) -> None:
    from itersum.evaluation.h10.encoders import FakeAdapterFactory
    from itersum.evaluation.h10.stages_release import run_verify

    export(tmp_path)
    with pytest.raises(IntegrityError, match="f1_sample"):
        run_verify(
            release_dir=tmp_path / "release",
            run_root=tmp_path,
            run_id="pilot-test",
            live=True,
            adapter_factory=FakeAdapterFactory(),
        )
    verification = json.loads((tmp_path / "verification.json").read_text(encoding="utf-8"))
    assert verification["checks"]["f1_sample"]["status"] == "checked"
    assert verification["checks"]["f1_sample"]["pass"] is False


def test_verify_missing_release_file_fails(tmp_path: Path) -> None:
    from itersum.evaluation.h10.stages_release import run_verify

    export(tmp_path)
    (tmp_path / "release" / "scores.jsonl").unlink()
    with pytest.raises(IntegrityError, match="hash"):
        run_verify(release_dir=tmp_path / "release", run_root=tmp_path, run_id="pilot-test")
