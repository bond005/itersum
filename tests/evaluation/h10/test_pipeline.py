"""H10-D6a: fixture check pipeline and manifest select."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.evaluation.h10.conftest import (
    FIXTURE_PATH,
    select_tables,
    valid_manifest,
    write_jsonl,
    write_manifest,
)

from itersum.evaluation.h10.errors import IntegrityError, InvalidInputError
from itersum.evaluation.h10.pipeline import (
    fixture_check,
    manifest_check,
    run_check_fixture,
    run_check_manifest,
    run_select_manifest,
    select_manifest,
    select_manifest_pilot,
)


def test_fixture_check_reproduces_expected() -> None:
    result = fixture_check(FIXTURE_PATH)
    assert result["expected_match"] is True
    assert result["expected_diffs"] == {}
    assert result["selection"]["development"]["modern"] == "gte:8:full"
    assert result["selection"]["development"]["legacy"] == "mnli:19:window"
    assert result["selection"]["development"]["overall"] == "gte:8:full"
    assert result["selection"]["development"]["r"]["gte:8:full"] == pytest.approx(
        1.0, abs=1e-10
    )
    assert result["selection"]["development"]["r"]["mnli:19:window"] == pytest.approx(
        0.6546536707079771, abs=1e-10
    )
    assert result["test"]["r_modern"] == pytest.approx(-1.0, abs=1e-10)
    assert result["test"]["r_legacy"] == pytest.approx(1.0, abs=1e-10)
    assert result["contrasts"]["H1"] == pytest.approx(-2.0, abs=1e-10)
    assert result["contrasts"]["H2"] == pytest.approx(-2.0, abs=1e-10)
    assert result["contrasts"]["H3"] is None
    assert result["undefined"] == "constant_prefix"
    assert result["decisions"]["confirmatory"] is False


def test_fixture_check_tampered_expected_exits_4(tmp_path: Path) -> None:
    data = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    data["expected"]["modern"] = "mbert:9:window"
    path = tmp_path / "fixture.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    assert run_check_fixture(path) == 4


def test_changing_test_ratings_cannot_alter_selection(tmp_path: Path) -> None:
    baseline = fixture_check(FIXTURE_PATH)
    data = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    for row in data["rows"]:
        if row[0] == "test":
            row[3] = 0  # все тестовые оценки меняются
    path = tmp_path / "fixture.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    changed = fixture_check(path)
    assert changed["selection"]["development"] == baseline["selection"]["development"]
    assert changed["expected_match"] is False  # тестовые r теперь другие


def test_run_check_fixture_ok_exits_0(tmp_path: Path) -> None:
    out = tmp_path / "check.json"
    assert run_check_fixture(FIXTURE_PATH, out) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["expected_match"] is True


def test_manifest_check_ok(tmp_path: Path) -> None:
    path = write_manifest(tmp_path, valid_manifest())
    result = manifest_check(path)
    assert result["status"] == "ok"
    assert result["errors"] == []


def test_manifest_check_invalid(tmp_path: Path) -> None:
    manifest = valid_manifest()
    manifest["unknown_field"] = 1
    path = write_manifest(tmp_path, manifest)
    result = manifest_check(path)
    assert result["status"] == "invalid"
    assert any("unknown_field" in e for e in result["errors"])


def test_select_manifest_pilot_folds(tmp_path: Path) -> None:
    """Пилотная симуляция: фолды по int(group_id,16) mod 5, пять исключений."""
    gte_rev = "9bbca17d9273fd0d03d5725c7a4b0f6b45142062"
    mnli_rev = "2a8f12d27941090092df78e4ba6f0928eb5eac98"
    mbert_rev = "3f076fdb1ab68d5b2880cb87a0886f315b8146f8"
    tasks = []
    pairs = []
    labels = []
    texts = []
    scores = []
    for index in range(6):
        group = f"{index:040x}"
        task_id = f"t{index}"
        pair_id = f"p{index}"
        ref_id = f"r{index}"
        cand_id = f"c{index}"
        tasks.append(
            {
                "task_id": task_id, "track": "A", "task": "grounded_qa",
                "language": "en", "domain": "science", "topic_id": f"top{index}",
                "group_id": group, "split": "pilot", "instruction": f"Q{index}",
                "evidence_ids": [], "reference_id": ref_id, "target_bin": "long",
                "provenance": "expert", "reserved": False,
            }
        )
        pairs.append(
            {
                "pair_id": pair_id, "task_id": task_id, "candidate_id": cand_id,
                "origin": "qwen", "variant": "core", "bin_ref": "long",
                "bin_cand": "long", "status": "ok",
            }
        )
        labels.append({"item_id": pair_id, "quality": (index % 3) / 2, "n_valid": 2,
                       "status": "ok"})
        for text_id, role in ((ref_id, "reference"), (cand_id, "candidate")):
            texts.append(
                {
                    "text_id": text_id, "source_ids": [], "language": "en",
                    "role": role, "text": f"{role} {index}",
                    "sha256": "0" * 64, "sections": [], "lengths": {},
                }
            )
        for model, revision, layer, mode, f1 in (
            ("Alibaba-NLP/gte-multilingual-base", gte_rev, 8, "full", 0.1 + index * 0.1),
            ("FacebookAI/roberta-large-mnli", mnli_rev, 19, "window", 0.9 - index * 0.05),
            ("bert-base-multilingual-cased", mbert_rev, 9, "window", 0.3),
        ):
            scores.append(
                {
                    "pair_id": pair_id, "model": model, "revision": revision,
                    "layer": layer, "mode": mode, "f1": min(f1, 1.0), "status": "ok",
                }
            )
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
    result = select_manifest_pilot(path, "en", "grounded_qa", "long")
    assert result["panel"] == "pilot"
    assert len(result["folds"]) == 5
    assert sum(result["frequencies"].values()) == 5
    assert result["n_pairs"] == 6
    assert all(o["fold"] == i for i, o in enumerate(result["folds"]))


def test_select_manifest_happy_path(tmp_path: Path) -> None:
    _, path = select_tables(tmp_path)
    result = select_manifest(path, "en", "grounded_qa", "long")
    assert result["modern"] == "gte:8:full"
    assert result["legacy"] == "mnli:19:window"
    assert result["overall"] == "gte:8:full"
    assert result["undefined"] == ["mbert:9:window"]
    assert result["n_pairs"] == 2
    assert result["n_groups"] == 1
    assert run_select_manifest(path, "en", "grounded_qa", "long") == 0


def test_select_manifest_duplicate_key(tmp_path: Path) -> None:
    tmp = tmp_path / "dup"
    tmp.mkdir()
    _, path = select_tables(tmp)
    scores_path = tmp / "scores"
    scores_path.write_text(
        scores_path.read_text(encoding="utf-8")
        + '{"pair_id": "p1", "model": "bert-base-multilingual-cased", '
        + '"revision": "3f076fdb1ab68d5b2880cb87a0886f315b8146f8", '
        + '"layer": 9, "mode": "window", "f1": 0.4, "status": "ok"}\n',
        encoding="utf-8",
    )
    with pytest.raises(IntegrityError):
        select_manifest(path, "en", "grounded_qa", "long")


def test_select_manifest_incomplete_matrix(tmp_path: Path) -> None:
    tmp = tmp_path / "inc"
    tmp.mkdir()
    _, path = select_tables(tmp)
    scores_path = tmp / "scores"
    lines = scores_path.read_text(encoding="utf-8").splitlines()
    scores_path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(InvalidInputError, match="incomplete"):
        select_manifest(path, "en", "grounded_qa", "long")


def test_select_manifest_test_id_rejected(tmp_path: Path) -> None:
    tmp = tmp_path / "test"
    tmp.mkdir()
    _, path = select_tables(tmp)
    tasks_path = tmp / "tasks"
    rows = [json.loads(line) for line in tasks_path.read_text(encoding="utf-8").splitlines()]
    rows[0]["split"] = "test"
    tasks_path.write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    with pytest.raises(IntegrityError, match="test"):
        select_manifest(path, "en", "grounded_qa", "long")


def test_select_manifest_missing_quality(tmp_path: Path) -> None:
    tmp = tmp_path / "q"
    tmp.mkdir()
    _, path = select_tables(tmp)
    labels_path = tmp / "labels"
    rows = [json.loads(line) for line in labels_path.read_text(encoding="utf-8").splitlines()]
    rows[0].pop("quality")
    labels_path.write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    with pytest.raises(InvalidInputError, match="quality"):
        select_manifest(path, "en", "grounded_qa", "long")


def test_select_manifest_reduced_mode_rejected(tmp_path: Path) -> None:
    manifest = valid_manifest()
    manifest["analysis"]["reduced"] = True
    path = write_manifest(tmp_path, manifest)
    with pytest.raises(InvalidInputError, match="reduced"):
        select_manifest(path, "en", "grounded_qa", "long")


def test_fixture_without_validation_rows(tmp_path: Path) -> None:
    data = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    data["rows"] = [row for row in data["rows"] if row[0] != "validation"]
    path = tmp_path / "fixture.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    result = fixture_check(path)
    assert result["selection"]["validation"] == {
        "r": {"modern": None, "legacy": None},
        "n_items": 0,
    }
    assert result["expected_match"] is True  # development/test не изменились


def test_expected_extra_key_not_computed(tmp_path: Path) -> None:
    data = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    data["expected"]["H5"] = 0.0
    path = tmp_path / "fixture.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    result = fixture_check(path)
    assert result["expected_match"] is False
    assert result["expected_diffs"]["H5"] == "not computed"


def test_expected_diff_message(tmp_path: Path) -> None:
    data = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    data["expected"]["H1"] = -3.0
    path = tmp_path / "fixture.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    result = fixture_check(path)
    assert result["expected_match"] is False
    assert "computed" in result["expected_diffs"]["H1"]
    assert "expected" in result["expected_diffs"]["H1"]


def test_manifest_check_missing_file(tmp_path: Path) -> None:
    with pytest.raises(InvalidInputError):
        manifest_check(tmp_path / "absent.json")


def test_manifest_check_bad_json(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    path.write_text("{oops", encoding="utf-8")
    with pytest.raises(InvalidInputError, match="JSON"):
        manifest_check(path)


def test_manifest_check_not_an_object(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    path.write_text("[1, 2]", encoding="utf-8")
    result = manifest_check(path)
    assert result["status"] == "invalid"
    assert any("not a JSON object" in e for e in result["errors"])


def test_select_manifest_missing_file(tmp_path: Path) -> None:
    with pytest.raises(InvalidInputError, match="cannot read manifest"):
        select_manifest(tmp_path / "absent.json", "en", "grounded_qa", "long")


def test_select_manifest_bad_json(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    path.write_text("{oops", encoding="utf-8")
    with pytest.raises(InvalidInputError, match="JSON"):
        select_manifest(path, "en", "grounded_qa", "long")


def test_select_manifest_not_an_object(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    path.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(InvalidInputError, match="not a JSON object"):
        select_manifest(path, "en", "grounded_qa", "long")


def test_fixture_no_modern_winner(tmp_path: Path) -> None:
    data = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    for row in data["rows"]:
        if row[0] == "development":
            row[4] = [0.5, 0.5, 0.5, row[4][3], row[4][4]]  # modern-столбцы постоянны
    path = tmp_path / "fixture.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    result = fixture_check(path)
    assert result["selection"]["development"]["modern"] is None
    assert result["selection"]["development"]["legacy"] == "mnli:19:window"
    assert result["selection"]["development"]["overall"] == "mnli:19:window"
    assert result["selection"]["validation"]["r"]["modern"] is None


def test_run_check_manifest_invalid_returns_2(tmp_path: Path) -> None:
    manifest = valid_manifest()
    manifest["phase"] = "production"
    path = write_manifest(tmp_path, manifest)
    assert run_check_manifest(path) == 2


def test_run_select_manifest_propagates_integrity(tmp_path: Path) -> None:
    tmp = tmp_path / "dup"
    tmp.mkdir()
    _, path = select_tables(tmp)
    scores_path = tmp / "scores"
    scores_path.write_text(
        scores_path.read_text(encoding="utf-8")
        + scores_path.read_text(encoding="utf-8").splitlines()[0]
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(IntegrityError):
        run_select_manifest(path, "en", "grounded_qa", "long")


def test_select_manifest_candidate_language_mismatch(tmp_path: Path) -> None:
    tmp = tmp_path / "lang"
    tmp.mkdir()
    _, path = select_tables(tmp)
    tasks_path = tmp / "tasks"
    rows = [json.loads(line) for line in tasks_path.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        row["language"] = "ru"
    tasks_path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    texts_path = tmp / "texts"
    text_rows = [
        json.loads(line) for line in texts_path.read_text(encoding="utf-8").splitlines()
    ]
    for row in text_rows:
        if row["role"] == "reference":
            row["language"] = "ru"
    texts_path.write_text(
        "".join(json.dumps(row) + "\n" for row in text_rows), encoding="utf-8"
    )
    with pytest.raises(InvalidInputError):
        select_manifest(path, "ru", "grounded_qa", "long")


def test_select_manifest_candidate_language_mismatch_reverse(tmp_path: Path) -> None:
    tmp = tmp_path / "langrev"
    tmp.mkdir()
    _, path = select_tables(tmp)
    texts_path = tmp / "texts"
    text_rows = [
        json.loads(line) for line in texts_path.read_text(encoding="utf-8").splitlines()
    ]
    for row in text_rows:
        if row["role"] == "candidate":
            row["language"] = "ru"
    texts_path.write_text(
        "".join(json.dumps(row) + "\n" for row in text_rows), encoding="utf-8"
    )
    with pytest.raises(InvalidInputError):
        select_manifest(path, "en", "grounded_qa", "long")


# -- веха 3: панели, leave-one-out, фиксированные слои, бутстрэп --------------


def test_select_manifest_includes_fixed_panels_and_loo(tmp_path: Path) -> None:
    _, path = select_tables(tmp_path)
    result = select_manifest(path, "en", "grounded_qa", "long")
    assert result["fixed"] == {
        "mbert:9:window": None,
        "mnli:19:window": pytest.approx(-1.0, abs=1e-10),
    }
    # В фикстуре нет полей судей — панели помечаются как missing.
    assert result["panels"]["mistral"]["status"] == "missing"
    assert result["panels"]["glm"]["status"] == "missing"
    # Исключение единственного семейства не оставляет пар — missing.
    assert result["leave_one_out"]["qwen"]["status"] == "missing"


def test_select_manifest_judge_panels(tmp_path: Path) -> None:
    manifest, path = select_tables(tmp_path)
    labels_path = path.parent / "labels"
    rows = [
        json.loads(line)
        for line in labels_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows[0]["mistral"] = 0.2
    rows[0]["glm"] = 0.1
    rows[1]["mistral"] = 0.8
    rows[1]["glm"] = 0.9
    labels_path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    result = select_manifest(path, "en", "grounded_qa", "long")
    for field in ("mistral", "glm"):
        panel = result["panels"][field]
        assert panel["status"] == "ok"
        assert panel["n_pairs"] == 2
        assert panel["modern"] is not None


def test_select_manifest_two_families_leave_one_out(tmp_path: Path) -> None:
    manifest, path = select_tables(tmp_path)
    pairs_path = path.parent / "pairs"
    rows = [
        json.loads(line)
        for line in pairs_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows[0]["origin"] = "gemma"
    pairs_path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    result = select_manifest(path, "en", "grounded_qa", "long")
    assert set(result["leave_one_out"]) == {"gemma", "qwen"}
    # После исключения семейства остаётся одна пара — корреляция неопределена.
    for family in ("gemma", "qwen"):
        assert result["leave_one_out"][family]["status"] == "no_eligible"
        assert result["leave_one_out"][family]["n_pairs"] == 1


def test_select_manifest_bootstrap_frequencies(tmp_path: Path) -> None:
    tmp = tmp_path / "boot"
    tmp.mkdir()
    manifest, path = select_tables(tmp)
    # Два задания в разных группах: g1 → t1/p1, g2 → t2/p2.
    tasks_path = tmp / "tasks"
    tasks = [
        json.loads(line)
        for line in tasks_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    tasks[1]["group_id"] = "g2"
    tasks_path.write_text(
        "".join(json.dumps(row) + "\n" for row in tasks), encoding="utf-8"
    )
    result = select_manifest(path, "en", "grounded_qa", "long", bootstrap_draws=10)
    frequencies = result["selection_frequencies"]
    assert frequencies["draws"] == 10
    defined = sum(frequencies["family"].values())
    assert frequencies["undefined"] + defined == 10
    assert sum(frequencies["layer"].values()) == defined
    # Розыгрыш из одной группы даёт неопределённый выбор; из двух — gte.
    assert set(frequencies["family"]) == {"gte"}
    assert set(frequencies["layer"]) == {"8"}


def test_select_manifest_bootstrap_needs_two_groups(tmp_path: Path) -> None:
    _, path = select_tables(tmp_path)
    with pytest.raises(InvalidInputError):
        select_manifest(path, "en", "grounded_qa", "long", bootstrap_draws=5)
