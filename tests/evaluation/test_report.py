"""E9 tests: §9.2 threshold checking (pure pass/fail matrix)."""

from __future__ import annotations

from itersum.evaluation import report

PASS = "PASS"
FAIL = "FAIL"
NOT_RUN = "NOT-RUN"
BLOCKED = "BLOCKED"
INFO = "INFO"


def inputs(**overrides: object) -> report.EvaluationInputs:
    values: dict[str, object] = {
        "ru_rouge2": 0.121,
        "en_rouge2": 0.151,
        "ru_bertscore": 0.501,
        "en_bertscore": 0.502,
        "ru_bertscore_baseline": 0.490,
        "en_bertscore_baseline": 0.491,
        "rejected": 2,
        "accepted": 98,
        "radgraph": 0.40,
        "radgraph_baseline": 0.35,
        "medical_blocked": False,
    }
    values.update(overrides)
    return report.EvaluationInputs(**values)  # type: ignore[arg-type]


def statuses(rows: report.ThresholdReport) -> dict[str, str]:
    return {row.key: row.status for row in rows.rows}


# -- ROUGE-2 rows are informational (E9-D2) --


def test_ru_rouge2_informational() -> None:
    """ROUGE rows never gate the release: measured values render as INFO."""
    assert statuses(report.check_thresholds(inputs()))["ru.rouge-2"] == INFO
    assert statuses(report.check_thresholds(inputs(ru_rouge2=0.05)))["ru.rouge-2"] == INFO
    assert statuses(report.check_thresholds(inputs(ru_rouge2=None)))["ru.rouge-2"] == NOT_RUN


def test_en_rouge2_informational() -> None:
    assert statuses(report.check_thresholds(inputs()))["en.rouge-2"] == INFO
    assert statuses(report.check_thresholds(inputs(en_rouge2=0.05)))["en.rouge-2"] == INFO
    assert statuses(report.check_thresholds(inputs(en_rouge2=None)))["en.rouge-2"] == NOT_RUN


# -- BERTScore deltas (E9 example 3) --


def test_bertscore_deltas() -> None:
    rows = statuses(report.check_thresholds(inputs()))
    # ru: 0.501 - 0.490 = 0.011 >= 0.01 -> PASS; en: 0.502 - 0.491 = 0.011 -> PASS
    assert rows["ru.bertscore-delta"] == PASS
    assert rows["en.bertscore-delta"] == PASS
    near = statuses(report.check_thresholds(inputs(ru_bertscore=0.499)))
    assert near["ru.bertscore-delta"] == FAIL  # delta 0.009 < 0.01
    missing = statuses(report.check_thresholds(inputs(ru_bertscore_baseline=None)))
    assert missing["ru.bertscore-delta"] == NOT_RUN


# -- rejection share (E9 example 4) --


def test_rejection_share() -> None:
    assert statuses(report.check_thresholds(inputs()))["rejection"] == PASS  # 2/100 = 2%
    edge = statuses(report.check_thresholds(inputs(rejected=5, accepted=95)))
    assert edge["rejection"] == PASS  # exactly 5% passes (<= threshold)
    over = statuses(report.check_thresholds(inputs(rejected=6, accepted=94)))
    assert over["rejection"] == FAIL
    missing = statuses(report.check_thresholds(inputs(rejected=None, accepted=None)))
    assert missing["rejection"] == NOT_RUN


# -- F1-RadGraph and the blocked flag (E9 example 6) --


def test_radgraph_and_blocked() -> None:
    rows = statuses(report.check_thresholds(inputs()))
    assert rows["radgraph"] == PASS
    below = statuses(report.check_thresholds(inputs(radgraph=0.30)))
    assert below["radgraph"] == FAIL
    blocked = statuses(report.check_thresholds(inputs(medical_blocked=True)))
    assert blocked["radgraph"] == BLOCKED
    missing = statuses(report.check_thresholds(inputs(radgraph=None)))
    assert missing["radgraph"] == NOT_RUN


def test_all_rows_present() -> None:
    report_obj = report.check_thresholds(inputs())
    assert [row.key for row in report_obj.rows] == [
        "ru.rouge-2",
        "en.rouge-2",
        "ru.bertscore-delta",
        "en.bertscore-delta",
        "rejection",
        "radgraph",
    ]
    for row in report_obj.rows:
        assert row.status in {PASS, FAIL, NOT_RUN, BLOCKED, INFO}
        if row.status in {PASS, FAIL}:
            assert row.measured is not None
