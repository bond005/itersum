"""H9-D8 (v3): тесты судьи Simple Criteria — метка Q, кэш, парсинг, ретраи."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from itersum.evaluation import h9_judge_v3 as v3
from itersum.evaluation.h9_judge import JudgeSettings
from itersum.evaluation.h9_judge_v3 import (
    MAX_SCORE,
    QLabel,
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
    calls: list[str] = field(default_factory=list)
    attempts: list[Any] = field(default_factory=list)

    def complete(
        self,
        prompt_text: str,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> str:
        self.calls.append(prompt_text)
        if not self.responses:
            raise AssertionError("unexpected call")
        return self.responses.pop(0)


def make_labeler(
    tmp_path: Path, responses: list[str]
) -> tuple[SimpleCriteriaLabeler, FakeClient]:
    client = FakeClient(responses=responses)
    labeler = SimpleCriteriaLabeler(
        make_settings(),
        client,
        make_prompt(),
        QLabelCache(tmp_path / "labels", "mistral"),
    )
    return labeler, client


# -- метка Q ------------------------------------------------------------------


def test_label_ok_q_normalized(tmp_path: Path) -> None:
    labeler, client = make_labeler(
        tmp_path, ['{"reason": "covers most", "score": 7}']
    )
    label = labeler.label("d1", "r", "selection", "short", "C text", "R text")
    assert label.status == "ok"
    assert label.score == 7
    assert label.q == pytest.approx(0.7)
    assert len(client.calls) == 1  # ровно один вызов судьи
    assert "C text" in client.calls[0]
    assert "R text" in client.calls[0]


def test_label_score_bounds(tmp_path: Path) -> None:
    for score, status in ((0, "ok"), (MAX_SCORE, "ok"), (11, "missing"), (-1, "missing")):
        labeler, _ = make_labeler(tmp_path / f"b{score}", [f'{{"reason": "x", "score": {score}}}'])
        label = labeler.label("d", "c", "sel", "long", "C", "R")
        assert label.status == status, score
        assert (label.q is not None) == (status == "ok")


def test_label_parse_failure_missing_not_cached(tmp_path: Path) -> None:
    labeler, client = make_labeler(tmp_path, ["not json", "not json"])
    label = labeler.label("d", "c", "sel", "short", "C", "R")
    assert label.status == "missing"
    assert label.q is None
    assert not label.cacheable
    assert len(client.calls) == 2  # один повтор парсинга


def test_label_cache_hit_skips_client(tmp_path: Path) -> None:
    labeler, client = make_labeler(tmp_path, ['{"reason": "ok", "score": 5}'])
    first = labeler.label("d", "c", "sel", "short", "C", "R")
    calls = len(client.calls)
    again = labeler.label("d", "c", "sel", "short", "C", "R")
    assert again.to_dict() == first.to_dict()
    assert len(client.calls) == calls


# -- идентичность и кэш --------------------------------------------------------


def test_criteria_identity_stable() -> None:
    assert criteria_identity() == criteria_identity()
    assert len(criteria_identity()) == 64


def test_label_cache_roundtrip(tmp_path: Path) -> None:
    cache = QLabelCache(tmp_path / "c", "mistral")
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
    restored = cache.get(key)
    assert restored is not None
    assert restored.to_dict() == label.to_dict()


def test_prompt_contains_definition_and_pair() -> None:
    prompt = make_prompt()
    sample = prompt.input_model(
        user_input=v3.USER_INPUT, response="CANDIDATE_TEXT", reference="REFERENCE_TEXT"
    )
    text = prompt.to_string(sample)
    assert v3.CRITERIA_DEFINITION[:40] in text
    assert "CANDIDATE_TEXT" in text
    assert "REFERENCE_TEXT" in text
