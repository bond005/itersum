"""E8 tests: the permissions gate and native metric extraction."""

from __future__ import annotations

from itersum.evaluation import medical


def test_gate_statuses() -> None:
    assert medical.MedicalGate(True, True).status() == "allowed"
    assert medical.MedicalGate(True, False).status() == "blocked"
    assert medical.MedicalGate(False, True).status() == "blocked"


def test_tasks_for_gate_excludes_mimic_when_blocked() -> None:
    allowed = medical.tasks_for_gate(medical.MedicalGate(True, True))
    assert allowed == medical.MED_TASKS
    blocked = medical.tasks_for_gate(medical.MedicalGate(False, True))
    assert medical.MIMIC_TASK not in blocked
    assert set(blocked) == set(medical.MED_TASKS) - {medical.MIMIC_TASK}


def test_mimic_repsum_first_in_task_list() -> None:
    assert medical.MED_TASKS[0] == medical.MIMIC_TASK


def test_extract_radgraph() -> None:
    assert medical.extract_radgraph({"f1_radgraph": 0.4}) == 0.4
    assert medical.extract_radgraph({"F1-RadGraph,none": 0.3}) == 0.3
    assert medical.extract_radgraph({"bleu": 0.5}) is None
    assert medical.extract_radgraph({"f1_radgraph": 0.2}, key="f1_radgraph") == 0.2
    assert medical.extract_radgraph({"f1_radgraph": 0.2}, key="other_key") is None
    assert medical.extract_radgraph({"f1_radgraph": None}) is None
