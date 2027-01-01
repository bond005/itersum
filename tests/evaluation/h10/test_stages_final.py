"""H10-D6a milestone 4: validate, freeze and test stages (stages_final).

Офлайн-тесты: фиктивные таблицы D4a, инъектируемые подпись/часы/RNG. Пинны:
ворота D6a §Pilot.4 у validate, связывание HMAC у freeze (запрет меток test),
проверка подписи до чтения test, контрасты H1–H3 с ресемплингом целых групп
(Бонферрони 0.625/99.375 для H1/H2, исследовательские 2.5/97.5 для прочих),
H5 для коротких корзин, точность предпочтений и контроли в results.json.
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


MODERN = "gte:8:full"
LEGACY = "mbert:9:window"


def split_rows(splits: dict[str, str]) -> list[dict[str, Any]]:
    return [
        {
            "group_id": group,
            "split": split_name,
            "reserved": False,
            "source_ids": [],
        }
        for group, split_name in sorted(splits.items())
    ]


def task_row(
    task_id: str,
    group_id: str,
    *,
    track: str = "A",
    language: str = "en",
    task: str = "grounded_qa",
    bin_: str = "long",
    split: str = "development",
) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "track": track,
        "task": task,
        "language": language,
        "domain": "tech",
        "topic_id": "top1",
        "group_id": group_id,
        "split": split,
        "instruction": "Answer the question.",
        "evidence_ids": [],
        "reference_id": f"ref-{task_id}",
        "target_bin": bin_,
        "provenance": "expert",
        "reserved": False,
    }


def pair_row(
    pair_id: str, task_id: str, *, origin: str = "qwen", bin_: str = "long"
) -> dict[str, Any]:
    return {
        "pair_id": pair_id,
        "task_id": task_id,
        "candidate_id": f"cand-{pair_id}",
        "origin": origin,
        "variant": "core",
        "bin_ref": bin_,
        "bin_cand": bin_,
        "status": "ok",
    }


def label_row(
    pair_id: str,
    *,
    quality: float = 0.7,
    human: float = 0.6,
    mistral: float = 0.5,
    glm: float = 0.9,
) -> dict[str, Any]:
    return {
        "item_id": pair_id,
        "mistral": mistral,
        "glm": glm,
        "quality": quality,
        "human": human,
        "n_valid": 6,
        "status": "ok",
    }


def human_review(
    review_id: str, item_id: str, reader: str, score: int, *, choice: str | None = None
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "review_id": review_id,
        "item_id": item_id,
        "reviewer_id": reader,
        "kind": "human",
        "view": 0,
        "order": "RC",
        "score": score,
        "status": "ok",
    }
    if choice is not None:
        row["choice"] = choice
    return row


def selection_json(
    *,
    language: str = "en",
    task: str = "grounded_qa",
    bin_: str = "long",
    track: str = "A",
    modern: str = MODERN,
    legacy: str = LEGACY,
) -> dict[str, Any]:
    return {
        "schema": "H10.1",
        "track": track,
        "language": language,
        "task": task,
        "bin": bin_,
        "panel": "development",
        "target": "quality",
        "modern": modern,
        "legacy": legacy,
        "overall": modern,
        "r": {modern: 0.8, legacy: 0.4},
        "undefined": [],
        "fixed": {},
        "panels": {},
        "leave_one_out": {},
        "n_pairs": 10,
        "n_groups": 5,
        "exclusions": 0,
        "input_sha256": "0" * 64,
    }


def write_selection(tmp_path: Path, name: str, payload: dict[str, Any]) -> Path:
    path = tmp_path / name
    path.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    return path


def manifest_data() -> dict[str, Any]:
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
            "permitted": ["generate", "export"],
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
            "models": [MODERN, LEGACY],
            "modes": ["full", "window", "prefix"],
            "tie": "latency",
            "resamples": 10000,
            "reduced": False,
        },
        "artifacts": [],
    }


def write_manifest(tmp_path: Path, data: dict[str, Any]) -> Path:
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    return path


def sha256_file(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def signer(*, key: bytes = b"k" * 32) -> Any:
    def sign(digest: bytes) -> str:
        import hmac

        return hmac.new(key, digest, "sha256").hexdigest()

    return sign


def verifier(*, key: bytes = b"k" * 32) -> Any:
    def verify(digest: bytes, signature: str) -> bool:
        import hmac

        return hmac.compare_digest(hmac.new(key, digest, "sha256").hexdigest(), signature)

    return verify


def validate_scene(tmp_path: Path) -> dict[str, Path]:
    """Валидационная сцена: 4 группы validation с человеческими разборами."""
    splits = {f"g{i}": "validation" for i in range(1, 5)}
    split_path = write_jsonl(tmp_path, "split.jsonl", split_rows(splits))
    tasks_path = write_jsonl(
        tmp_path,
        "tasks.jsonl",
        [task_row(f"t{i}", f"g{i}", split="validation") for i in range(1, 5)],
    )
    labels = [
        label_row("p1", quality=0.6, human=0.5),
        label_row("p2", quality=0.7, human=0.6),
        label_row("p3", quality=0.8, human=0.8),
        label_row("p4", quality=0.9, human=0.9),
    ]
    labels_path = write_jsonl(tmp_path, "labels.jsonl", labels)
    pairs_path = write_jsonl(
        tmp_path,
        "pairs.jsonl",
        [pair_row(f"p{i}", f"t{i}") for i in range(1, 5)],
    )
    reviews = []
    for index, pair_id in enumerate(("p1", "p2", "p3", "p4")):
        reviews.append(human_review(f"h{index}a", pair_id, "reader1", index + 4))
        reviews.append(human_review(f"h{index}b", pair_id, "reader2", index + 4))
    reviews_path = write_jsonl(tmp_path, "reviews.jsonl", reviews)
    agreement_path = write_jsonl(
        tmp_path,
        "agreement.json",
        [{"item_id": p, "n_valid": 2, "status": "ok"} for p in ("p1", "p2", "p3", "p4")],
    )
    attempts_path = write_jsonl(
        tmp_path,
        "attempts.jsonl",
        [
            {
                "request_id": "r1",
                "key": "p1:qwen",
                "attempt": 0,
                "finish_reason": "stop",
                "input_tokens": 10,
                "output_tokens": 5,
                "cost": 0.001,
                "ok": True,
            }
        ],
    )
    selection_path = write_selection(tmp_path, "selection.json", selection_json())
    comparisons_path = write_jsonl(tmp_path, "comparisons.jsonl", [])
    return {
        "split": split_path,
        "tasks": tasks_path,
        "labels": labels_path,
        "pairs": pairs_path,
        "reviews": reviews_path,
        "agreement": agreement_path,
        "attempts": attempts_path,
        "selection": selection_path,
        "comparisons": comparisons_path,
    }


def test_kappa_perfect_agreement_is_one() -> None:
    from itersum.evaluation.h10.stages_final import quadratic_weighted_kappa

    assert quadratic_weighted_kappa([0, 1, 2, 3], [0, 1, 2, 3]) == pytest.approx(1.0)


def test_kappa_length_mismatch_rejected() -> None:
    from itersum.evaluation.h10.stages_final import quadratic_weighted_kappa

    with pytest.raises(ValueError):
        quadratic_weighted_kappa([0, 1], [0])


def test_kappa_disagreement_below_one() -> None:
    from itersum.evaluation.h10.stages_final import quadratic_weighted_kappa

    value = quadratic_weighted_kappa([0, 1, 2, 3], [0, 1, 3, 2])
    assert value is not None and value < 1.0


def test_validate_all_gates_pass(tmp_path: Path) -> None:
    from itersum.evaluation.h10.stages_final import run_validate

    scene = validate_scene(tmp_path)
    payload = run_validate(
        selections=[scene["selection"]],
        labels=scene["labels"],
        pairs=scene["pairs"],
        split=scene["split"],
        tasks=scene["tasks"],
        reviews=scene["reviews"],
        agreement=scene["agreement"],
        attempts=scene["attempts"],
        comparisons=scene["comparisons"],
        run_root=tmp_path,
        run_id="r1",
    )
    assert payload["pass"] is True
    assert payload["schema"] == "H10.1"
    kappa_gate = next(g for g in payload["gates"] if g["gate"] == "reader_kappa")
    assert kappa_gate["pass"] is True
    assert kappa_gate["value"] >= 0.6
    written = json.loads((tmp_path / "validation.json").read_text(encoding="utf-8"))
    assert written["pass"] is True
    assert payload["reports"]["cost"]["total"] == pytest.approx(0.001)


def test_validate_absent_readers_blocked(tmp_path: Path) -> None:
    from itersum.evaluation.h10.stages_final import run_validate

    scene = validate_scene(tmp_path)
    (scene["reviews"]).write_text("", encoding="utf-8")
    with pytest.raises(IntegrityError):
        run_validate(
            selections=[scene["selection"]],
            labels=scene["labels"],
            pairs=scene["pairs"],
            split=scene["split"],
            tasks=scene["tasks"],
            reviews=scene["reviews"],
            agreement=scene["agreement"],
            attempts=scene["attempts"],
            comparisons=scene["comparisons"],
            run_root=tmp_path,
            run_id="r1",
        )
    written = json.loads((tmp_path / "validation.json").read_text(encoding="utf-8"))
    assert written["pass"] is False
    assert written["blocked"]


def test_validate_failed_gate_exits_integrity_and_writes_file(tmp_path: Path) -> None:
    from itersum.evaluation.h10.stages_final import run_validate

    scene = validate_scene(tmp_path)
    labels = read_jsonl(scene["labels"])
    labels[0]["human"] = 0.9  # ломает монотонность quality↔human
    write_jsonl(tmp_path, "labels.jsonl", labels)
    with pytest.raises(IntegrityError):
        run_validate(
            selections=[scene["selection"]],
            labels=scene["labels"],
            pairs=scene["pairs"],
            split=scene["split"],
            tasks=scene["tasks"],
            reviews=scene["reviews"],
            agreement=scene["agreement"],
            attempts=scene["attempts"],
            comparisons=scene["comparisons"],
            run_root=tmp_path,
            run_id="r1",
        )
    written = json.loads((tmp_path / "validation.json").read_text(encoding="utf-8"))
    assert written["pass"] is False
    gates = {g["gate"]: g for g in written["gates"]}
    assert gates["spearman_quality_human"]["pass"] is False


def test_validate_reports_distribution_shift(tmp_path: Path) -> None:
    from itersum.evaluation.h10.stages_final import run_validate

    scene = validate_scene(tmp_path)
    splits = {f"g{i}": "validation" for i in range(1, 3)} | {"g7": "development"}
    write_jsonl(tmp_path, "split.jsonl", split_rows(splits))
    tasks = [task_row(f"t{i}", f"g{i}", split="validation") for i in range(1, 3)]
    tasks.append(task_row("t7", "g7", split="development"))
    write_jsonl(tmp_path, "tasks.jsonl", tasks)
    labels = [
        label_row("p1", quality=0.6, human=0.5),
        label_row("p2", quality=0.7, human=0.6),
        label_row("p7", quality=0.9, human=0.9),
    ]
    write_jsonl(tmp_path, "labels.jsonl", labels)
    write_jsonl(
        tmp_path,
        "pairs.jsonl",
        [pair_row("p1", "t1"), pair_row("p2", "t2"), pair_row("p7", "t7")],
    )
    reviews = [
        human_review("h1a", "p1", "reader1", 4),
        human_review("h1b", "p1", "reader2", 4),
        human_review("h2a", "p2", "reader1", 5),
        human_review("h2b", "p2", "reader2", 5),
    ]
    write_jsonl(tmp_path, "reviews.jsonl", reviews)
    payload = run_validate(
        selections=[scene["selection"]],
        labels=scene["labels"],
        pairs=scene["pairs"],
        split=scene["split"],
        tasks=scene["tasks"],
        reviews=scene["reviews"],
        agreement=scene["agreement"],
        attempts=scene["attempts"],
        comparisons=scene["comparisons"],
        run_root=tmp_path,
        run_id="r1",
    )
    shift = payload["reports"]["distribution_shift"]
    assert any(row["language"] == "en" for row in shift)
    dev = next(row for row in shift if row["language"] == "en")
    assert dev["dev_mean"] == pytest.approx(0.9)
    assert dev["val_mean"] == pytest.approx(0.65)


def test_freeze_binds_components_and_signature(tmp_path: Path) -> None:
    from itersum.evaluation.h10.stages_final import run_freeze

    splits = {"g1": "validation", "g2": "validation"}
    write_jsonl(tmp_path, "split.jsonl", split_rows(splits))
    write_jsonl(
        tmp_path,
        "tasks.jsonl",
        [task_row("t1", "g1", split="validation"), task_row("t2", "g2", split="validation")],
    )
    write_jsonl(tmp_path, "pairs.jsonl", [pair_row("p1", "t1"), pair_row("p2", "t2")])
    write_jsonl(tmp_path, "labels.jsonl", [label_row("p1"), label_row("p2")])
    selection_path = write_selection(tmp_path, "selection.json", selection_json())
    sign = signer()
    payload = run_freeze(
        selections=[selection_path],
        split=tmp_path / "split.jsonl",
        labels=tmp_path / "labels.jsonl",
        pairs=tmp_path / "pairs.jsonl",
        tasks=tmp_path / "tasks.jsonl",
        manifest=manifest_data(),
        run_root=tmp_path,
        run_id="r1",
        signer=sign,
        verifier=verifier(),
    )
    assert payload["scheme"] == "hmac-sha256"
    assert payload["signer"] == "custodian"
    assert payload["signature"] == sign(payload["digest"].encode("utf-8"))
    entries = payload["components"]["selection"]
    assert entries == [{"path": "selection.json", "sha256": sha256_file(selection_path)}]
    written = json.loads((tmp_path / "freeze.json").read_text(encoding="utf-8"))
    assert written["digest"] == payload["digest"]


def test_freeze_rejects_test_labels(tmp_path: Path) -> None:
    from itersum.evaluation.h10.stages_final import run_freeze

    splits = {"g1": "validation", "g2": "test"}
    write_jsonl(tmp_path, "split.jsonl", split_rows(splits))
    write_jsonl(
        tmp_path,
        "tasks.jsonl",
        [task_row("t1", "g1", split="validation"), task_row("t2", "g2", split="test")],
    )
    write_jsonl(tmp_path, "pairs.jsonl", [pair_row("p1", "t1"), pair_row("p2", "t2")])
    write_jsonl(tmp_path, "labels.jsonl", [label_row("p1"), label_row("p2")])
    selection_path = write_selection(tmp_path, "selection.json", selection_json())
    with pytest.raises(IntegrityError, match="test"):
        run_freeze(
            selections=[selection_path],
            split=tmp_path / "split.jsonl",
            labels=tmp_path / "labels.jsonl",
            pairs=tmp_path / "pairs.jsonl",
            tasks=tmp_path / "tasks.jsonl",
            manifest=manifest_data(),
            run_root=tmp_path,
            run_id="r1",
            signer=signer(),
            verifier=verifier(),
        )


def test_freeze_rejects_unjoinable_label(tmp_path: Path) -> None:
    from itersum.evaluation.h10.stages_final import run_freeze

    write_jsonl(tmp_path, "split.jsonl", split_rows({"g1": "validation"}))
    write_jsonl(tmp_path, "tasks.jsonl", [task_row("t1", "g1", split="validation")])
    write_jsonl(tmp_path, "pairs.jsonl", [pair_row("p1", "t1")])
    write_jsonl(tmp_path, "labels.jsonl", [label_row("p1"), label_row("unknown-pair")])
    selection_path = write_selection(tmp_path, "selection.json", selection_json())
    with pytest.raises(IntegrityError):
        run_freeze(
            selections=[selection_path],
            split=tmp_path / "split.jsonl",
            labels=tmp_path / "labels.jsonl",
            pairs=tmp_path / "pairs.jsonl",
            tasks=tmp_path / "tasks.jsonl",
            manifest=manifest_data(),
            run_root=tmp_path,
            run_id="r1",
            signer=signer(),
            verifier=verifier(),
        )


def score_row(
    pair_id: str,
    config_id: str,
    f1: float,
    *,
    model: str | None = None,
    revision: str | None = None,
    layer: int = 1,
    mode: str = "full",
) -> dict[str, Any]:
    key, layer_text, mode_text = config_id.split(":")
    from itersum.evaluation.h10.contracts import MODELS as D5A

    spec = D5A[key]
    return {
        "pair_id": pair_id,
        "model": spec.model_id if model is None else model,
        "revision": spec.revision if revision is None else revision,
        "layer": int(layer_text) if layer_text.isdigit() else layer,
        "mode": mode_text,
        "f1": f1,
        "status": "ok",
    }


def write_scores(tmp_path: Path, rows: list[dict[str, Any]]) -> Path:
    import pandas as pd

    path = tmp_path / "scores.parquet"
    pd.DataFrame(rows).to_parquet(path, index=False)
    return path


def make_scene(tmp_path: Path) -> dict[str, Path]:
    """Тестовая сцена: 4 группы test (по заданию) × 2 пары; оценки растут.

    F1 modern почти линейно следует human, legacy/окно/префикс — с шумом,
    так что контрасты H1–H3 положительны, розыгрыши не дают постоянных
    столбцов (внутри группы оценки различаются), а точность предпочтений
    считается внутри заданий (по две пары на задание).
    """
    humans = [0.40, 0.45, 0.55, 0.60, 0.70, 0.75, 0.85, 0.90]
    legacy_f1 = [0.55, 0.45, 0.60, 0.40, 0.52, 0.48, 0.58, 0.42]
    window_f1 = [h + 0.45 * (i % 2) - 0.225 for i, h in enumerate(humans)]
    prefix_f1 = [h + 0.60 * (i % 2) - 0.30 for i, h in enumerate(humans)]
    pair_to_task = [f"t{(i // 2) + 1}" for i in range(8)]
    splits = {f"g{i}": "test" for i in range(1, 5)}
    split_path = write_jsonl(tmp_path, "split.jsonl", split_rows(splits))
    tasks_path = write_jsonl(
        tmp_path,
        "tasks.jsonl",
        [task_row(f"t{i}", f"g{i}", split="test") for i in range(1, 5)],
    )
    labels = [label_row(f"p{i + 1}", human=humans[i]) for i in range(8)]
    labels_path = write_jsonl(tmp_path, "labels.jsonl", labels)
    pairs_path = write_jsonl(
        tmp_path,
        "pairs.jsonl",
        [pair_row(f"p{i + 1}", pair_to_task[i]) for i in range(8)],
    )
    # F1 modern почти идеально коррелирует с human, legacy — слабо.
    scores = []
    for i in range(8):
        pair_id = f"p{i + 1}"
        scores.append(score_row(pair_id, MODERN, humans[i] + 0.01 * (i % 2)))
        scores.append(score_row(pair_id, LEGACY, legacy_f1[i]))
        scores.append(score_row(pair_id, "gte:8:window", window_f1[i]))
        scores.append(score_row(pair_id, "gte:8:prefix", prefix_f1[i]))
        scores.append(score_row(pair_id, "mbert:6:window", legacy_f1[i] + 0.01))
    scores_path = write_scores(tmp_path, scores)
    texts = [
        {
            "text_id": f"ref-t{i + 1}",
            "source_ids": [],
            "language": "en",
            "role": "reference",
            "text": f"Reference text number {i + 1} with enough words to compare.",
            "sha256": "0" * 64,
            "sections": [],
            "lengths": {"chars": 30},
        }
        for i in range(4)
    ] + [
        {
            "text_id": f"cand-p{i + 1}",
            "source_ids": [],
            "language": "en",
            "role": "candidate",
            "text": f"Candidate text number {i + 1} with enough words to compare.",
            "sha256": "0" * 64,
            "sections": [],
            "lengths": {"chars": 30},
        }
        for i in range(8)
    ]
    texts_path = write_jsonl(tmp_path, "texts.jsonl", texts)
    selection_path = write_selection(tmp_path, "selection.json", selection_json())
    freeze_payload = _make_freeze(
        tmp_path, selection_path, split_path, labels_path, pairs_path, tasks_path
    )
    return {
        "split": split_path,
        "tasks": tasks_path,
        "labels": labels_path,
        "pairs": pairs_path,
        "scores": scores_path,
        "texts": texts_path,
        "selection": selection_path,
        "freeze": freeze_payload,
    }


def _make_freeze(
    tmp_path: Path,
    selection_path: Path,
    split_path: Path,
    labels_path: Path,
    pairs_path: Path,
    tasks_path: Path,
) -> Path:
    from itersum.evaluation.h10.stages_final import run_freeze

    real_labels = labels_path.read_bytes()
    labels_path.write_text("", encoding="utf-8")  # до заморозки меток test нет
    try:
        run_freeze(
            selections=[selection_path],
            split=split_path,
            labels=labels_path,
            pairs=pairs_path,
            tasks=tasks_path,
            manifest=manifest_data(),
            run_root=tmp_path,
            run_id="r1",
            signer=signer(),
            verifier=verifier(),
        )
    finally:
        labels_path.write_bytes(real_labels)  # хранитель добавляет их после заморозки
    return tmp_path / "freeze.json"


def test_test_requires_valid_signature(tmp_path: Path) -> None:
    from itersum.evaluation.h10.stages_final import run_test

    scene = make_scene(tmp_path)
    bad_verifier = verifier(key=b"other")
    with pytest.raises(IntegrityError, match="signature"):
        run_test(
            freeze=scene["freeze"],
            selections=[scene["selection"]],
            labels=scene["labels"],
            pairs=scene["pairs"],
            tasks=scene["tasks"],
            split=scene["split"],
            scores=scene["scores"],
            texts=scene["texts"],
            run_root=tmp_path,
            run_id="r1",
            verifier=bad_verifier,
        )


def test_test_missing_freeze_is_integrity(tmp_path: Path) -> None:
    from itersum.evaluation.h10.stages_final import run_test

    scene = make_scene(tmp_path)
    (tmp_path / "freeze.json").unlink()
    with pytest.raises(IntegrityError, match="freeze"):
        run_test(
            freeze=tmp_path / "freeze.json",
            selections=[scene["selection"]],
            labels=scene["labels"],
            pairs=scene["pairs"],
            tasks=scene["tasks"],
            split=scene["split"],
            scores=scene["scores"],
            texts=scene["texts"],
            run_root=tmp_path,
            run_id="r1",
            verifier=verifier(),
        )


def test_test_changed_selection_rejected(tmp_path: Path) -> None:
    from itersum.evaluation.h10.stages_final import run_test

    scene = make_scene(tmp_path)
    changed = write_selection(tmp_path, "selection.json", selection_json(bin_="short"))
    with pytest.raises(IntegrityError, match="changed"):
        run_test(
            freeze=scene["freeze"],
            selections=[changed],
            labels=scene["labels"],
            pairs=scene["pairs"],
            tasks=scene["tasks"],
            split=scene["split"],
            scores=scene["scores"],
            texts=scene["texts"],
            run_root=tmp_path,
            run_id="r1",
            verifier=verifier(),
        )


def test_test_contrasts_bounds_and_decisions(tmp_path: Path) -> None:
    from itersum.evaluation.h10.stages_final import run_test

    scene = make_scene(tmp_path)
    run_test(
        freeze=scene["freeze"],
        selections=[scene["selection"]],
        labels=scene["labels"],
        pairs=scene["pairs"],
        tasks=scene["tasks"],
        split=scene["split"],
        scores=scene["scores"],
        texts=scene["texts"],
        run_root=tmp_path,
        run_id="r1",
        verifier=verifier(),
        n_draws=200,
    )
    written = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert written["schema"] == "H10.1"
    row = written["rows"][0]
    assert row["modern"] == MODERN
    assert row["legacy"] == LEGACY
    h1 = row["hypotheses"]["H1"]
    assert h1["contrast"] > 0.0
    assert h1["n_replicates"] == 200
    assert h1["confirmatory"] is True
    assert h1["bounds"][0] < h1["contrast"] < h1["bounds"][1]
    assert h1["decision"] in {"gain_supported", "gain_ruled_out", "inconclusive"}
    h3 = row["hypotheses"]["H3"]
    assert h3["confirmatory"] is False
    assert row["n_pairs"] == 8
    assert row["n_groups"] == 4
    assert row["missing"]["pairs"] == 0
    fixed = row["fixed"]
    assert "mbert:6:window" in fixed


def test_test_h3_undefined_when_prefix_missing(tmp_path: Path) -> None:
    from itersum.evaluation.h10.stages_final import run_test

    scene = make_scene(tmp_path)
    import pandas as pd

    frame = pd.read_parquet(scene["scores"])
    frame = frame[frame["mode"] != "prefix"]
    frame.to_parquet(scene["scores"], index=False)
    payload = run_test(
        freeze=scene["freeze"],
        selections=[scene["selection"]],
        labels=scene["labels"],
        pairs=scene["pairs"],
        tasks=scene["tasks"],
        split=scene["split"],
        scores=scene["scores"],
        texts=scene["texts"],
        run_root=tmp_path,
        run_id="r1",
        verifier=verifier(),
        n_draws=100,
    )
    row = payload["rows"][0]
    h3 = row["hypotheses"]["H3"]
    assert h3["contrast"] is None
    assert h3["decision"] == "undefined"
    assert h3["reason"]


def test_test_h5_for_short_bin_rows(tmp_path: Path) -> None:
    from itersum.evaluation.h10.stages_final import run_test

    scene = make_scene(tmp_path)
    short_tasks = [
        dict(task_row(f"t{i}", f"g{i}", split="test", bin_="short")) for i in range(1, 5)
    ]
    write_jsonl(tmp_path, "tasks.jsonl", short_tasks)
    short = write_selection(
        tmp_path,
        "selection-short.json",
        selection_json(bin_="short"),
    )
    _make_freeze(
        tmp_path,
        short,
        scene["split"],
        scene["labels"],
        scene["pairs"],
        tmp_path / "tasks.jsonl",
    )
    payload = run_test(
        freeze=tmp_path / "freeze.json",
        selections=[short],
        labels=scene["labels"],
        pairs=scene["pairs"],
        tasks=tmp_path / "tasks.jsonl",
        split=scene["split"],
        scores=scene["scores"],
        texts=scene["texts"],
        run_root=tmp_path,
        run_id="r1",
        verifier=verifier(),
        n_draws=100,
    )
    row = payload["rows"][0]
    h5 = row["hypotheses"]["H5"]
    assert h5["confirmatory"] is False
    assert h5["contrast"] > 0.0
    assert h5["decision"] in {"acceptable", "loss", "inconclusive", "undefined"}


def test_test_preference_accuracy_and_controls(tmp_path: Path) -> None:
    from itersum.evaluation.h10.stages_final import run_test

    scene = make_scene(tmp_path)
    payload = run_test(
        freeze=scene["freeze"],
        selections=[scene["selection"]],
        labels=scene["labels"],
        pairs=scene["pairs"],
        tasks=scene["tasks"],
        split=scene["split"],
        scores=scene["scores"],
        texts=scene["texts"],
        run_root=tmp_path,
        run_id="r1",
        verifier=verifier(),
        n_draws=100,
    )
    row = payload["rows"][0]
    assert row["preference"]["accuracy"] == pytest.approx(1.0)
    assert row["controls"]["length_ratio"]["mean"] is not None
    assert row["controls"]["jaccard"]["mean"] is not None


def test_test_incomplete_winner_column_counts_missing(tmp_path: Path) -> None:
    from itersum.evaluation.h10.stages_final import run_test

    scene = make_scene(tmp_path)
    import pandas as pd

    frame = pd.read_parquet(scene["scores"])
    frame = frame[~((frame["pair_id"] == "p4") & (frame["mode"] == "full"))]
    frame.to_parquet(scene["scores"], index=False)
    payload = run_test(
        freeze=scene["freeze"],
        selections=[scene["selection"]],
        labels=scene["labels"],
        pairs=scene["pairs"],
        tasks=scene["tasks"],
        split=scene["split"],
        scores=scene["scores"],
        texts=scene["texts"],
        run_root=tmp_path,
        run_id="r1",
        verifier=verifier(),
        n_draws=100,
    )
    row = payload["rows"][0]
    assert row["missing"]["cells"] == 1  # gte:8:full без p4
    h1 = row["hypotheses"]["H1"]
    assert h1["reason"] is not None or h1["contrast"] is not None


def test_validate_rejects_unknown_selection_shape(tmp_path: Path) -> None:
    from itersum.evaluation.h10.stages_final import run_validate

    scene = validate_scene(tmp_path)
    bad = write_selection(tmp_path, "selection.json", {"nope": True})
    with pytest.raises(InvalidInputError):
        run_validate(
            selections=[bad],
            labels=scene["labels"],
            pairs=scene["pairs"],
            split=scene["split"],
            tasks=scene["tasks"],
            reviews=scene["reviews"],
            agreement=scene["agreement"],
            attempts=scene["attempts"],
            comparisons=scene["comparisons"],
            run_root=tmp_path,
            run_id="r1",
        )


def test_test_h4_transfer_b_to_a(tmp_path: Path) -> None:
    from itersum.evaluation.h10.stages_final import run_test

    scene = make_scene(tmp_path)
    # Победитель B (bge:12:full) на A-парах коррелирует чуть лучше победителя A.
    import pandas as pd

    frame = pd.read_parquet(scene["scores"])
    humans = [0.40, 0.45, 0.55, 0.60, 0.70, 0.75, 0.85, 0.90]
    bge_rows = [
        score_row(f"p{i + 1}", "bge:12:full", humans[i] + 0.005) for i in range(8)
    ]
    frame = pd.concat([frame, pd.DataFrame(bge_rows)], ignore_index=True)
    frame.to_parquet(scene["scores"], index=False)
    b_selection = write_selection(
        tmp_path,
        "selection-b.json",
        selection_json(track="B", modern="bge:12:full"),
    )
    from itersum.evaluation.h10.stages_final import run_freeze

    real_labels = scene["labels"].read_bytes()
    scene["labels"].write_text("", encoding="utf-8")
    try:
        run_freeze(
            selections=[scene["selection"], b_selection],
            split=scene["split"],
            labels=scene["labels"],
            pairs=scene["pairs"],
            tasks=scene["tasks"],
            manifest=manifest_data(),
            run_root=tmp_path,
            run_id="r1",
            signer=signer(),
            verifier=verifier(),
        )
    finally:
        scene["labels"].write_bytes(real_labels)
    payload = run_test(
        freeze=tmp_path / "freeze.json",
        selections=[scene["selection"], b_selection],
        labels=scene["labels"],
        pairs=scene["pairs"],
        tasks=scene["tasks"],
        split=scene["split"],
        scores=scene["scores"],
        texts=scene["texts"],
        run_root=tmp_path,
        run_id="r1",
        verifier=verifier(),
        n_draws=100,
    )
    h4 = payload["H4"]["entries"][0]
    assert h4["b_modern"] == "bge:12:full"
    assert h4["contrast"] is not None
    assert h4["hypothesis"]["decision"] in {"acceptable", "loss", "inconclusive", "undefined"}


def test_validate_kappa_below_threshold_fails(tmp_path: Path) -> None:
    from itersum.evaluation.h10.stages_final import run_validate

    scene = validate_scene(tmp_path)
    reviews = read_jsonl(scene["reviews"])
    for row in reviews:
        if row["reviewer_id"] == "reader2":
            row["score"] = int(row["score"]) + 2  # систематический сдвиг → каппа низкая
    write_jsonl(tmp_path, "reviews.jsonl", reviews)
    with pytest.raises(IntegrityError, match="below_threshold|gates"):
        run_validate(
            selections=[scene["selection"]],
            labels=scene["labels"],
            pairs=scene["pairs"],
            split=scene["split"],
            tasks=scene["tasks"],
            reviews=scene["reviews"],
            agreement=scene["agreement"],
            attempts=scene["attempts"],
            comparisons=scene["comparisons"],
            run_root=tmp_path,
            run_id="r1",
        )
    written = json.loads((tmp_path / "validation.json").read_text(encoding="utf-8"))
    kappa = next(g for g in written["gates"] if g["gate"] == "reader_kappa")
    assert kappa["pass"] is False
    assert kappa["reason"] == "below_threshold"


def test_validate_c_gates_with_data(tmp_path: Path) -> None:
    from itersum.evaluation.h10.stages_final import run_validate

    scene = validate_scene(tmp_path)
    write_jsonl(
        tmp_path,
        "tasks.jsonl",
        [
            dict(
                task_row("c1", "g1", split="validation", track="C", task="closeness"),
                reference_id="anchor1",
            )
        ],
    )
    write_jsonl(
        tmp_path,
        "comparisons.jsonl",
        [
            {
                "comparison_id": f"c{i}",
                "task_id": "c1",
                "left_pair": f"p{i}",
                "right_pair": f"p{i + 1}",
                "stratum": "easy",
            }
            for i in range(1, 5)
        ],
    )
    labels = [
        {"item_id": f"c{i}", "choice": "left", "human_choice": "left", "n_valid": 4, "status": "ok"}
        for i in range(1, 4)
    ] + [
        {"item_id": "c4", "choice": "right", "human_choice": "left", "n_valid": 4, "status": "ok"}
    ]
    write_jsonl(tmp_path, "labels.jsonl", labels)
    payload = run_validate(
        selections=[scene["selection"]],
        labels=scene["labels"],
        pairs=scene["pairs"],
        split=scene["split"],
        tasks=scene["tasks"],
        reviews=scene["reviews"],
        agreement=scene["agreement"],
        attempts=scene["attempts"],
        comparisons=scene["comparisons"],
        run_root=tmp_path,
        run_id="r1",
    )
    gates = {g["gate"]: g for g in payload["gates"]}
    assert gates["c_decisive_share"]["value"] == 1.0
    assert gates["c_decisive_agreement"]["value"] == pytest.approx(0.75)


def test_validate_missing_c_comparisons_blocked(tmp_path: Path) -> None:
    from itersum.evaluation.h10.stages_final import run_validate

    scene = validate_scene(tmp_path)
    write_jsonl(
        tmp_path,
        "tasks.jsonl",
        [dict(task_row("c1", "g1", split="validation", track="C", task="closeness"))],
    )
    write_jsonl(tmp_path, "comparisons.jsonl", [])
    with pytest.raises(IntegrityError):
        run_validate(
            selections=[scene["selection"]],
            labels=scene["labels"],
            pairs=scene["pairs"],
            split=scene["split"],
            tasks=scene["tasks"],
            reviews=scene["reviews"],
            agreement=scene["agreement"],
            attempts=scene["attempts"],
            comparisons=scene["comparisons"],
            run_root=tmp_path,
            run_id="r1",
        )
    written = json.loads((tmp_path / "validation.json").read_text(encoding="utf-8"))
    assert written["blocked"] == ["missing_comparisons"]


def test_freeze_default_signer_uses_custodian_key_file(tmp_path: Path, monkeypatch: Any) -> None:
    from itersum.evaluation.h10.stages_final import run_freeze

    splits = {"g1": "validation"}
    write_jsonl(tmp_path, "split.jsonl", split_rows(splits))
    write_jsonl(tmp_path, "tasks.jsonl", [task_row("t1", "g1", split="validation")])
    write_jsonl(tmp_path, "pairs.jsonl", [pair_row("p1", "t1")])
    write_jsonl(tmp_path, "labels.jsonl", [label_row("p1")])
    selection_path = write_selection(tmp_path, "selection.json", selection_json())
    key_file = tmp_path / "custodian.key"
    key_file.write_text("ab" * 32, encoding="utf-8")
    monkeypatch.setenv("H10_CUSTODIAN_KEY_FILE", str(key_file))
    payload = run_freeze(
        selections=[selection_path],
        split=tmp_path / "split.jsonl",
        labels=tmp_path / "labels.jsonl",
        pairs=tmp_path / "pairs.jsonl",
        tasks=tmp_path / "tasks.jsonl",
        manifest=manifest_data(),
        run_root=tmp_path,
        run_id="r1",
    )
    assert payload["signature"]
    import hmac

    expected = hmac.new(bytes.fromhex("ab" * 32), payload["digest"].encode(), "sha256").hexdigest()
    assert payload["signature"] == expected


def test_freeze_rejects_bad_custodian_key_file(tmp_path: Path, monkeypatch: Any) -> None:
    from itersum.evaluation.h10.stages_final import run_freeze

    write_jsonl(tmp_path, "split.jsonl", split_rows({"g1": "validation"}))
    write_jsonl(tmp_path, "tasks.jsonl", [task_row("t1", "g1", split="validation")])
    write_jsonl(tmp_path, "pairs.jsonl", [pair_row("p1", "t1")])
    write_jsonl(tmp_path, "labels.jsonl", [label_row("p1")])
    selection_path = write_selection(tmp_path, "selection.json", selection_json())
    key_file = tmp_path / "custodian.key"
    key_file.write_text("not-hex", encoding="utf-8")
    monkeypatch.setenv("H10_CUSTODIAN_KEY_FILE", str(key_file))
    with pytest.raises(InvalidInputError, match="64 hex"):
        run_freeze(
            selections=[selection_path],
            split=tmp_path / "split.jsonl",
            labels=tmp_path / "labels.jsonl",
            pairs=tmp_path / "pairs.jsonl",
            tasks=tmp_path / "tasks.jsonl",
            manifest=manifest_data(),
            run_root=tmp_path,
            run_id="r1",
        )


def test_test_rejects_changed_split(tmp_path: Path) -> None:
    from itersum.evaluation.h10.stages_final import run_test

    scene = make_scene(tmp_path)
    write_jsonl(
        tmp_path,
        "split.jsonl",
        split_rows({f"g{i}": "test" for i in range(1, 5)} | {"g9": "test"}),
    )
    with pytest.raises(IntegrityError, match="changed"):
        run_test(
            freeze=scene["freeze"],
            selections=[scene["selection"]],
            labels=scene["labels"],
            pairs=scene["pairs"],
            tasks=scene["tasks"],
            split=tmp_path / "split.jsonl",
            scores=scene["scores"],
            texts=scene["texts"],
            run_root=tmp_path,
            run_id="r1",
            verifier=verifier(),
        )


def test_test_one_group_gives_one_component_reason(tmp_path: Path) -> None:
    from itersum.evaluation.h10.stages_final import run_test

    scene = make_scene(tmp_path)
    # Оставляем одну группу test с двумя парами; замораживаем уже изменённую карту.
    split_path = write_jsonl(
        tmp_path,
        "split.jsonl",
        split_rows({"g1": "test"} | {f"g{i}": "development" for i in range(2, 5)}),
    )
    tasks_path = write_jsonl(
        tmp_path,
        "tasks.jsonl",
        [dict(task_row("t1", "g1", split="test"))]
        + [dict(task_row(f"t{i}", f"g{i}", split="development")) for i in range(2, 5)],
    )
    real_labels = scene["labels"].read_bytes()
    scene["labels"].write_text("", encoding="utf-8")
    try:
        from itersum.evaluation.h10.stages_final import run_freeze

        run_freeze(
            selections=[scene["selection"]],
            split=split_path,
            labels=scene["labels"],
            pairs=scene["pairs"],
            tasks=tasks_path,
            manifest=manifest_data(),
            run_root=tmp_path,
            run_id="r1",
            signer=signer(),
            verifier=verifier(),
        )
    finally:
        scene["labels"].write_bytes(real_labels)
    payload = run_test(
        freeze=tmp_path / "freeze.json",
        selections=[scene["selection"]],
        labels=scene["labels"],
        pairs=scene["pairs"],
        tasks=tasks_path,
        split=split_path,
        scores=scene["scores"],
        texts=scene["texts"],
        run_root=tmp_path,
        run_id="r1",
        verifier=verifier(),
    )
    row = payload["rows"][0]
    assert row["hypotheses"]["H1"]["reason"] == "one_component"


def test_test_invalid_selection_config_rejected(tmp_path: Path) -> None:
    from itersum.evaluation.h10.stages_final import run_test

    scene = make_scene(tmp_path)
    bad = write_selection(tmp_path, "selection.json", selection_json(modern="nope:1:full"))
    _make_freeze(
        tmp_path,
        bad,
        scene["split"],
        scene["labels"],
        scene["pairs"],
        scene["tasks"],
    )
    with pytest.raises(InvalidInputError):
        run_test(
            freeze=tmp_path / "freeze.json",
            selections=[bad],
            labels=scene["labels"],
            pairs=scene["pairs"],
            tasks=scene["tasks"],
            split=scene["split"],
            scores=scene["scores"],
            texts=scene["texts"],
            run_root=tmp_path,
            run_id="r1",
            verifier=verifier(),
        )


def test_h4_absent_without_a_row(tmp_path: Path) -> None:
    from itersum.evaluation.h10.stages_final import run_test

    scene = make_scene(tmp_path)
    b_selection = write_selection(
        tmp_path, "selection-b.json", selection_json(track="B", modern="bge:12:full")
    )
    real_labels = scene["labels"].read_bytes()
    scene["labels"].write_text("", encoding="utf-8")
    try:
        from itersum.evaluation.h10.stages_final import run_freeze

        run_freeze(
            selections=[b_selection],
            split=scene["split"],
            labels=scene["labels"],
            pairs=scene["pairs"],
            tasks=scene["tasks"],
            manifest=manifest_data(),
            run_root=tmp_path,
            run_id="r1",
            signer=signer(),
            verifier=verifier(),
        )
    finally:
        scene["labels"].write_bytes(real_labels)
    payload = run_test(
        freeze=tmp_path / "freeze.json",
        selections=[b_selection],
        labels=scene["labels"],
        pairs=scene["pairs"],
        tasks=scene["tasks"],
        split=scene["split"],
        scores=scene["scores"],
        texts=scene["texts"],
        run_root=tmp_path,
        run_id="r1",
        verifier=verifier(),
        n_draws=50,
    )
    assert "H4" not in payload


def test_validate_kappa_uses_only_human_reviews(tmp_path: Path) -> None:
    from itersum.evaluation.h10.stages_final import run_validate

    scene = validate_scene(tmp_path)
    reviews = read_jsonl(scene["reviews"])
    reviews.append(
        {
            "review_id": "model-1",
            "item_id": "p1",
            "reviewer_id": "mistral",
            "kind": "model",
            "view": 0,
            "order": "RC",
            "score": 0,  # модельная оценка не должна влиять на каппу читателей
            "status": "ok",
        }
    )
    write_jsonl(tmp_path, "reviews.jsonl", reviews)
    payload = run_validate(
        selections=[scene["selection"]],
        labels=scene["labels"],
        pairs=scene["pairs"],
        split=scene["split"],
        tasks=scene["tasks"],
        reviews=scene["reviews"],
        agreement=scene["agreement"],
        attempts=scene["attempts"],
        comparisons=scene["comparisons"],
        run_root=tmp_path,
        run_id="r1",
    )
    kappa = next(g for g in payload["gates"] if g["gate"] == "reader_kappa")
    assert kappa["n"] == 4  # только человеческие пары разборов
    assert kappa["value"] == pytest.approx(1.0)


def test_validate_kappa_exactly_at_threshold_passes(tmp_path: Path) -> None:
    from itersum.evaluation.h10.stages_final import run_validate

    scene = validate_scene(tmp_path)
    # 10 пунктов, обе читательницы дают по 5 нулей и 5 единиц,
    # ровно 2 расхождения → каппа ровно 0.6 (порог ≥ 0.60 выполняется).
    splits = {f"g{i}": "validation" for i in range(1, 11)}
    write_jsonl(tmp_path, "split.jsonl", split_rows(splits))
    write_jsonl(
        tmp_path,
        "tasks.jsonl",
        [task_row(f"t{i}", f"g{i}", split="validation") for i in range(1, 11)],
    )
    write_jsonl(
        tmp_path,
        "pairs.jsonl",
        [pair_row(f"p{i}", f"t{i}") for i in range(1, 11)],
    )
    write_jsonl(
        tmp_path,
        "labels.jsonl",
        [
            label_row(f"p{i}", quality=0.5 + 0.01 * i, human=0.5 + 0.01 * i)
            for i in range(1, 11)
        ],
    )
    first = [0] * 5 + [1] * 5
    second = [0] * 6 + [1] * 4
    # Одно расхождение (0,1) и одно (1,0): поменяем p6 и p10.
    second[5] = 0  # p6: (0,0)
    second[9] = 1  # p10: (1,1) — пока согласие
    reviews = []
    for i in range(10):
        reviews.append(human_review(f"a{i}", f"p{i + 1}", "reader1", first[i]))
        reviews.append(human_review(f"b{i}", f"p{i + 1}", "reader2", second[i]))
    # Два расхождения: p5 (0,1) и p6 (1,0).
    reviews[8] = human_review("a5", "p5", "reader1", 0)
    reviews[9] = human_review("b5", "p5", "reader2", 1)
    reviews[10] = human_review("a6", "p6", "reader1", 1)
    reviews[11] = human_review("b6", "p6", "reader2", 0)
    write_jsonl(tmp_path, "reviews.jsonl", reviews)
    payload = run_validate(
        selections=[scene["selection"]],
        labels=scene["labels"],
        pairs=scene["pairs"],
        split=scene["split"],
        tasks=scene["tasks"],
        reviews=scene["reviews"],
        agreement=scene["agreement"],
        attempts=scene["attempts"],
        comparisons=scene["comparisons"],
        run_root=tmp_path,
        run_id="r1",
    )
    kappa = next(g for g in payload["gates"] if g["gate"] == "reader_kappa")
    assert kappa["value"] == pytest.approx(0.6)
    assert kappa["pass"] is True
