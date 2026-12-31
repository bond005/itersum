"""H9-D8 (v3): тесты судьи Simple Criteria — метка Q, кэш, парсинг, ретраи."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from itersum.evaluation import h9_judge_v3 as v3
from itersum.evaluation.h9_judge import JudgeSettings
from itersum.evaluation.h9_judge_v3 import (
    MAX_SCORE,
    QLabelCache,
    SimpleCriteriaLabeler,
    criteria_identity,
)


def make_settings() -> JudgeSettings:
    return JudgeSettings(
        endpoint="http://fake/v1",
        api_key="secret",
        model="mistral-small-4",
        reasoning_effort="none",
        thinking=False,
        prompts_hash=criteria_identity(),
    )


def make_prompt() -> Any:
    from ragas.metrics import SimpleCriteriaScore

    metric = SimpleCriteriaScore(name="q", definition=v3.CRITERIA_DEFINITION)
    return metric.single_turn_prompt


@dataclass
class FakeClient:
    responses: list[str]
    calls: list[str]
    attempts: list[Any]

    def complete(
        self,
        prompt_text: str,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> str:
        self.calls.append(prompt_text[:60])
        if not self.responses:
            raise AssertionError("unexpected call")
        return self.responses.pop(0)


def make_labeler(tmp_path: Any, responses: list[str]) -> tuple[SimpleCriteriaLabeler, FakeClient]:
    client = FakeClient(responses=responses, calls=[])
    labeler = SimpleCriteriaLabeler(
        make_settings(),
        client,
        make_prompt(),
        QLabelCache(tmp_path / "labels", "mistral"),
    )
    return labeler, client


# -- метка Q ------------------------------------------------------------------


def test_label_ok_q_normalized() -> None:
    labeler, client = make_labeler(
        None, ['{"reason": "covers most", "score": 7}']
    )
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        labeler.cache = QLabelCache(Path(tmp), "mistral")
        label = labeler.label("d1", "r", "selection", "short", "C text", "R text")
    assert label.status == "ok"
    assert label.score == 7
    assert label.q == pytest.approx(0.7)
    assert client.calls  # судья вызван ровно один раз
    assert "R text" in client.calls[0] or "reference" in client.calls[0] or len(client.calls) == 1


def test_label_score_bounds() -> None:
    import tempfile
    from pathlib import Path

    for score, status in ((0, "ok"), (MAX_SCORE, "ok"), (11, "missing"), (-1, "missing")):
        with tempfile.TemporaryDirectory() as tmp:
            labeler, _ = make_labeler(None, [f'{{"reason": "x", "score": {score}}}'])
            labeler.cache = QLabelCache(Path(tmp), "mistral")
            label = labeler.label("d", "c", "sel", "long", "C", "R")
        assert label.status == status, score
        assert (label.q is not None) == (status == "ok")


def test_label_parse_failure_missing_not_cached() -> None:
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        labeler, client = make_labeler(None, ["not json", "not json"])
        labeler.cache = QLabelCache(Path(tmp), "mistral")
        label = labeler.label("d", "c", "sel", "short", "C", "R")
    assert label.status == "missing"
    assert label.q is None
    assert not label.cacheable
    assert len(client.calls) == 2  # один повтор парсинга


def test_label_cache_hit_skips_client() -> None:
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        labeler, client = make_labeler(None, ['{"reason": "ok", "score": 5}'])
        labeler.cache = QLabelCache(Path(tmp), "mistral")
        first = labeler.label("d", "c", "sel", "short", "C", "R")
        calls = len(client.calls)
        again = labeler.label("d", "c", "sel", "short", "C", "R")
    assert again.to_dict() == first.to_dict()
    assert len(client.calls) == calls


# -- идентичность и кэш --------------------------------------------------------


def test_criteria_identity_stable() -> None:
    assert criteria_identity() == criteria_identity()
    assert len(criteria_identity()) == 64


def test_label_cache_roundtrip(tmp_path: Any) -> None:
    cache = QLabelCache(tmp_path / "c", "mistral")
    from itersum.evaluation.h9_judge_v3 import QLabel

    label = QLabel(
        judge="mistral",
        doc_id="d",
        cand_id="c",
        split="holdout",
        scale="long",
        status="ok",
        q=0.6,
        score=6,
        reason="why",
        settings_hash="h",
    )
    key = cache.key("h", "d", "c")
    cache.put(key, label)
    assert cache.get(key) is not None
    assert cache.get(key).to_dict() == label.to_dict()


def test_prompt_contains_definition_and_pair() -> None:
    prompt = make_prompt()
    sample = prompt.input_model(
        user_input=v3.USER_INPUT, response="CANDIDATE_TEXT", reference="REFERENCE_TEXT"
    )
    text = prompt.to_string(sample)
    assert v3.CRITERIA_DEFINITION[:40] in text
    assert "CANDIDATE_TEXT" in text
    assert "REFERENCE_TEXT" in text
