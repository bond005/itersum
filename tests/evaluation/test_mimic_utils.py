"""E8-D2 tests: local mimic_repsum task utils (no radgraph at import)."""

from __future__ import annotations

from pathlib import Path

import pytest

from itersum.evaluation.tasks import mimic_utils

TASKS_DIR = Path(__file__).resolve().parents[2] / "src/itersum/evaluation/tasks"


def test_mimic_doc_to_text_and_target_impressions_before_findings() -> None:
    text = (
        "some clinical note text      "
        "IMPRESSION: impression text here      "
        "FINDING: finding text here"
    )
    doc = {"extractive_notes_summ": text}
    target = mimic_utils.mimic_doc_to_target(doc)
    prompt = mimic_utils.mimic_doc_to_text(doc)
    assert target == "IMPRESSION: impression text here"
    assert "Given the findings: FINDING: finding text here" in prompt
    assert prompt.endswith("Summarize the findings.")


def test_mimic_doc_to_target_findings_before_impressions() -> None:
    text = "FINDING: early finding      IMPRESSION: the impression"
    doc = {"extractive_notes_summ": text}
    assert mimic_utils.mimic_doc_to_target(doc) == "IMPRESSION: the impression"


def test_mimic_doc_to_text_short_findings_fall_back_to_head() -> None:
    # FINDING отсутствует: находки пусты и заменяются началом текста
    # (поведение закреплённой задачи: len(findings) < 5 < len(impressions)).
    text = "head text here " * 30 + "IMPRESSION: the impression"
    doc = {"extractive_notes_summ": text}
    prompt = mimic_utils.mimic_doc_to_text(doc)
    assert prompt.startswith("Given the findings: head text here")


def test_mimic_process_results_short_outputs_are_nan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        mimic_utils,
        "_metric_scores",
        lambda pred, refs: {  # не вызывается
            "bleu": 0.5,
            "rouge1": 0.5,
            "rouge2": 0.5,
            "rougeL": 0.5,
            "bleurt": 0.5,
            "bert_score": 0.5,
        },
    )
    doc = {"extractive_notes_summ": "IMPRESSION: abc      FINDING: def"}
    result = mimic_utils.mimic_process_results(doc, ["ab"])
    assert result["bleu"] != result["bleu"]  # NaN
    assert "F1-Radgraph" not in result


def test_mimic_process_results_returns_all_native_metrics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_metric_scores(pred: object, refs: object) -> dict[str, float]:
        return {
            "bleu": 0.1,
            "rouge1": 0.2,
            "rouge2": 0.3,
            "rougeL": 0.4,
            "bleurt": 0.5,
            "bert_score": 0.6,
        }

    monkeypatch.setattr(mimic_utils, "_metric_scores", fake_metric_scores)
    doc = {"extractive_notes_summ": "IMPRESSION: a long impression      FINDING: a long finding"}
    result = mimic_utils.mimic_process_results(doc, ["a long summary prediction"])
    assert result == {
        "bleu": 0.1,
        "rouge1": 0.2,
        "rouge2": 0.3,
        "rougeL": 0.4,
        "bleurt": 0.5,
        "bert_score": 0.6,
    }


def test_local_mimic_yaml_contract() -> None:
    yaml_text = (TASKS_DIR / "mimic_repsum_local.yaml").read_text(encoding="utf-8")
    assert "task: mimic_repsum_local" in yaml_text
    assert "dataset_path: dmacres/mimiciii-hospitalcourse-meta" in yaml_text
    assert "doc_to_text: !function mimic_utils.mimic_doc_to_text" in yaml_text
    assert "process_results: !function mimic_utils.mimic_process_results" in yaml_text
    assert "F1-Radgraph" not in yaml_text  # RadGraph считается отдельно (med-env)
