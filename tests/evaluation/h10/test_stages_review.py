"""H10-D6a milestone 2: review stage (pairs/comparisons → blinded judge reviews)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from itersum.evaluation.h10.canonical import canonical_sha256
from itersum.evaluation.h10.errors import InvalidInputError
from itersum.evaluation.h10.providers import (
    CallFingerprint,
    FakeProvider,
    ProviderResult,
    TokenBudget,
    Usage,
)
from itersum.evaluation.h10.stages import run_review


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


def texts_rows() -> list[dict[str, Any]]:
    return [
        {
            "text_id": "ref1",
            "source_ids": [],
            "language": "en",
            "role": "reference",
            "text": "Reference answer.",
            "sha256": sha256("Reference answer."),
            "sections": [],
            "lengths": {},
        },
        {
            "text_id": "cand1",
            "source_ids": [],
            "language": "en",
            "role": "candidate",
            "text": "Candidate answer.",
            "sha256": sha256("Candidate answer."),
            "sections": [],
            "lengths": {},
        },
        {
            "text_id": "cand2",
            "source_ids": [],
            "language": "en",
            "role": "candidate",
            "text": "Another candidate.",
            "sha256": sha256("Another candidate."),
            "sections": [],
            "lengths": {},
        },
        {
            "text_id": "anchor1",
            "source_ids": [],
            "language": "en",
            "role": "anchor",
            "text": "Anchor article text.",
            "sha256": sha256("Anchor article text."),
            "sections": [],
            "lengths": {},
        },
    ]


def c_task_row() -> dict[str, Any]:
    return {
        "task_id": "c1",
        "track": "C",
        "task": "relatedness",
        "language": "en",
        "domain": "history",
        "topic_id": "top1",
        "group_id": "g1",
        "split": "development",
        "instruction": "Which article is closer?",
        "evidence_ids": [],
        "reference_id": "anchor1",
        "target_bin": "long",
        "provenance": "editorial",
        "reserved": False,
    }


def a_task_row() -> dict[str, Any]:
    return {
        "task_id": "t1",
        "track": "A",
        "task": "grounded_qa",
        "language": "en",
        "domain": "science",
        "topic_id": "top1",
        "group_id": "g1",
        "split": "development",
        "instruction": "Answer the question.",
        "evidence_ids": [],
        "reference_id": "ref1",
        "target_bin": "long",
        "provenance": "expert",
        "reserved": False,
    }


def pair_row(variant: str = "core", status: str = "ok") -> dict[str, Any]:
    return {
        "pair_id": "p1",
        "task_id": "t1",
        "candidate_id": "cand1",
        "origin": "qwen",
        "variant": variant,
        "bin_ref": "long",
        "bin_cand": "long",
        "status": status,
    }


def comparison_row() -> dict[str, Any]:
    return {
        "comparison_id": "comp1",
        "task_id": "c1",
        "left_pair": "p1",
        "right_pair": "p2",
        "stratum": "hard",
    }


def prompts() -> dict[str, Any]:
    return {
        "review": {"en": "REVIEW", "ru": "REVIEW-RU"},
        "ab": {"en": "AB-RUBRIC", "ru": "AB-RUBRIC-RU"},
        "c": {"en": "C-RUBRIC", "ru": "C-RUBRIC-RU"},
        "views": ["VIEW0", "VIEW1", "VIEW2"],
    }


def budget() -> TokenBudget:
    return TokenBudget(
        ceiling=10.0, input_cap=1_000_000, output_cap=1_000_000, price_per_million=0.0
    )


class Judge(FakeProvider):
    """Судья: разбирает последнюю строку входного JSON и выдаёт вердикт."""

    def __init__(self, *, verdict: dict[str, Any] | None = None, **kwargs: Any) -> None:
        super().__init__(role="judge", **kwargs)
        self.verdict = verdict

    def __call__(
        self,
        attempt: int,
        fingerprint: CallFingerprint,
        *,
        system: str | None = None,
        user: str = "",
    ) -> ProviderResult:
        super().__call__(attempt, fingerprint, system=system, user=user)
        if self.verdict is not None:
            return ProviderResult(
                True, "stop", json.dumps(self.verdict, ensure_ascii=False), Usage(1, 1)
            )
        try:
            payload = json.loads(user.rsplit("\n", 1)[-1])
        except Exception:
            return ProviderResult(False, "malformed", None, None)
        if "anchor" in payload:
            verdict: dict[str, Any] = {"reason": "ok", "choice": "left"}
        else:
            verdict = {"reason": "ok", "score": 7}
        return ProviderResult(True, "stop", json.dumps(verdict, ensure_ascii=False), Usage(1, 1))


class RawJudge(Judge):
    """Возвращает прозу вместо JSON — проверка отклонения постороннего текста."""

    def __call__(
        self,
        attempt: int,
        fingerprint: CallFingerprint,
        *,
        system: str | None = None,
        user: str = "",
    ) -> ProviderResult:
        super().__call__(attempt, fingerprint, system=system, user=user)
        return ProviderResult(True, "stop", "Sure, here is the score: 7", Usage(1, 1))


class DictJudge(Judge):
    """Возвращает уже разобранный JSON-словарь (как живой адаптер вехи 4)."""

    def __call__(
        self,
        attempt: int,
        fingerprint: CallFingerprint,
        *,
        system: str | None = None,
        user: str = "",
    ) -> ProviderResult:
        super().__call__(attempt, fingerprint, system=system, user=user)
        if self.verdict is not None:
            verdict = dict(self.verdict)
        else:
            payload = json.loads(user.rsplit("\n", 1)[-1])
            verdict = (
                {"reason": "ok", "choice": "left"}
                if "anchor" in payload
                else {"reason": "ok", "score": 7}
            )
        return ProviderResult(True, "stop", verdict, Usage(1, 1))


def run(
    tmp_path: Path,
    pairs: list[dict[str, Any]],
    providers: dict[str, Any],
    *,
    comparisons: list[dict[str, Any]] | None = None,
    texts: list[dict[str, Any]] | None = None,
    mask_fn: Any = None,
    **kwargs: Any,
) -> dict[str, int]:
    money = kwargs.pop("budget", budget())
    return run_review(
        write_jsonl(tmp_path, "pairs.jsonl", pairs),
        write_jsonl(tmp_path, "comparisons.jsonl", comparisons or []),
        write_jsonl(tmp_path, "texts.jsonl", texts if texts is not None else texts_rows()),
        write_jsonl(tmp_path, "tasks.jsonl", [a_task_row(), c_task_row()]),
        tmp_path,
        run_id="r1",
        providers=providers,
        prompts=prompts(),
        budget=money,
        mask_fn=mask_fn,
        sleep=lambda _delay: None,
        **kwargs,
    )


def test_happy_path_a_pair_six_reviews(tmp_path: Path) -> None:
    mistral = Judge(family="mistral", name="mistral", seed=42)
    glm = Judge(family="glm", name="glm", seed=43)
    summary = run(tmp_path, [pair_row()], {"mistral": mistral, "glm": glm})
    assert summary == {
        "rows_in": 1,
        "rows_ok": 1,
        "rows_excluded": 0,
        "rows_failed": 0,
        "rows_pending": 0,
    }
    reviews = read_jsonl(tmp_path / "reviews.jsonl")
    assert len(reviews) == 6
    assert {r["reviewer_id"] for r in reviews} == {"mistral", "glm"}
    assert {r["kind"] for r in reviews} == {"model"}
    orders = [r["order"] for r in reviews]
    assert orders.count("RC") == 4
    assert orders.count("CR") == 2
    assert all(r["score"] == 7 for r in reviews)


def test_dict_judge_output_accepted(tmp_path: Path) -> None:
    """Живой адаптер вехи 4 возвращает разобранный словарь, а не строку."""
    mistral = DictJudge(family="mistral", name="mistral", seed=42)
    glm = DictJudge(family="glm", name="glm", seed=43)
    summary = run(tmp_path, [pair_row()], {"mistral": mistral, "glm": glm})
    assert summary["rows_ok"] == 1
    reviews = read_jsonl(tmp_path / "reviews.jsonl")
    assert len(reviews) == 6
    assert all(r["score"] == 7 for r in reviews)


def test_dict_judge_output_validated(tmp_path: Path) -> None:
    """Словарь живого адаптера проходит ту же проверку полей, что и строка."""
    mistral = DictJudge(
        family="mistral", name="mistral", seed=42,
        verdict={"reason": "ok", "score": "seven"},
    )
    summary = run(tmp_path, [pair_row()], {"mistral": mistral})
    assert summary["rows_failed"] == 1


def test_ab_views_use_correct_key_order(tmp_path: Path) -> None:
    mistral = Judge(family="mistral", name="mistral", seed=42)
    run(tmp_path, [pair_row()], {"mistral": mistral})
    payloads = [json.loads(rendered.rsplit("\n", 1)[-1]) for _a, rendered in mistral.inputs]
    assert list(payloads[0].keys()) == ["reference", "candidate"]
    assert list(payloads[1].keys()) == ["candidate", "reference"]
    assert list(payloads[2].keys()) == ["reference", "candidate"]


def test_separate_conversation_per_view(tmp_path: Path) -> None:
    mistral = Judge(family="mistral", name="mistral", seed=42)
    run(tmp_path, [pair_row()], {"mistral": mistral})
    assert len(mistral.inputs) == 3
    assert mistral.inputs[0][1] != mistral.inputs[1][1]


def test_b_pair_requires_coverage_and_support(tmp_path: Path) -> None:
    mistral = Judge(
        family="mistral",
        name="mistral",
        seed=42,
        verdict={"reason": "ok", "score": 7, "coverage": 6, "support": 8},
    )
    summary = run(tmp_path, [pair_row(variant="translation")], {"mistral": mistral})
    assert summary["rows_ok"] == 1
    reviews = read_jsonl(tmp_path / "reviews.jsonl")
    assert all(r["coverage"] == 6 and r["support"] == 8 for r in reviews)


def test_translation_role_candidate_accepted(tmp_path: Path) -> None:
    """Кандидат B-пары с ролью translation (реальный вывод этапа translate)
    принимается, а не отклоняется как «pair texts missing»."""
    mistral = Judge(
        family="mistral",
        name="mistral",
        seed=42,
        verdict={"reason": "ok", "score": 7, "coverage": 6, "support": 8},
    )
    texts = texts_rows()
    texts[1]["role"] = "translation"
    summary = run(
        tmp_path, [pair_row(variant="translation")], {"mistral": mistral}, texts=texts
    )
    assert summary["rows_ok"] == 1
    reviews = read_jsonl(tmp_path / "reviews.jsonl")
    assert all(r["coverage"] == 6 and r["support"] == 8 for r in reviews)


def test_translation_pair_requests_coverage_and_support(tmp_path: Path) -> None:
    """Запрос B-пары явно требует coverage/support у судьи (иначе он их опускает)."""
    mistral = Judge(
        family="mistral",
        name="mistral",
        seed=42,
        verdict={"reason": "ok", "score": 7, "coverage": 6, "support": 8},
    )
    run(tmp_path, [pair_row(variant="translation")], {"mistral": mistral})
    for _attempt, rendered in mistral.inputs:
        assert "coverage and support" in rendered


def test_judge_context_overflow_flags_cell_without_crash(tmp_path: Path) -> None:
    """Вход пары, не влезающий в контекст судьи, помечает клетку unavailable,
    а не роняет этап (I1 до отправки)."""
    mistral = Judge(family="mistral", name="mistral", seed=42, context_cap=50)
    summary = run(tmp_path, [pair_row(variant="translation")], {"mistral": mistral})
    assert summary["rows_failed"] == 1
    assert mistral.calls == []
    reviews = read_jsonl(tmp_path / "reviews.jsonl")
    assert len(reviews) == 3
    assert all(r["status"] == "failed" for r in reviews)
    assert all("cell unavailable" in r["reason"] for r in reviews)


def test_core_pair_does_not_request_coverage(tmp_path: Path) -> None:
    mistral = Judge(family="mistral", name="mistral", seed=42)
    run(tmp_path, [pair_row(variant="core")], {"mistral": mistral})
    for _attempt, rendered in mistral.inputs:
        assert "coverage and support" not in rendered


def test_b_pair_missing_coverage_fails(tmp_path: Path) -> None:
    mistral = Judge(
        family="mistral", name="mistral", seed=42, verdict={"reason": "ok", "score": 5}
    )
    summary = run(tmp_path, [pair_row(variant="translation")], {"mistral": mistral})
    assert summary["rows_failed"] == 1
    attempts = read_jsonl(tmp_path / "attempts.jsonl")
    assert len(attempts) == 6  # три вида × повтор испорченного вывода


def test_c_comparison_two_orders_swapped(tmp_path: Path) -> None:
    mistral = Judge(family="mistral", name="mistral", seed=42)
    summary = run(
        tmp_path,
        [pair_row(), dict(pair_row(), pair_id="p2", candidate_id="cand2")],
        {"mistral": mistral},
        comparisons=[comparison_row()],
    )
    assert summary["rows_ok"] == 3
    reviews = [
        r for r in read_jsonl(tmp_path / "reviews.jsonl") if r["item_id"] == "comp1"
    ]
    assert len(reviews) == 2
    by_order = {r["order"]: r["choice"] for r in reviews}
    assert by_order == {"LR": "left", "RL": "right"}  # отображение в канонические ID
    payloads = [
        json.loads(rendered.rsplit("\n", 1)[-1])
        for _a, rendered in mistral.inputs
        if json.loads(rendered.rsplit("\n", 1)[-1]).get("anchor") is not None
    ]
    assert payloads[0]["left"] == "Candidate answer."
    assert payloads[1]["left"] == "Another candidate."


def test_prose_score_bool_and_eleven_rejected(tmp_path: Path) -> None:
    mistral = Judge(
        family="mistral", name="mistral", seed=42,
        verdict={"reason": "ok", "score": True},
    )
    summary = run(tmp_path, [pair_row()], {"mistral": mistral})
    assert summary["rows_failed"] == 1
    eleven = Judge(
        family="mistral", name="mistral", seed=42,
        verdict={"reason": "ok", "score": 11},
    )
    summary = run(tmp_path, [pair_row()], {"mistral": eleven})
    assert summary["rows_failed"] == 1
    prose = RawJudge(family="mistral", name="mistral", seed=42)
    summary = run(tmp_path, [pair_row()], {"mistral": prose})
    assert summary["rows_failed"] == 1


def test_masking_substitutions_logged(tmp_path: Path) -> None:
    mistral = Judge(family="mistral", name="mistral", seed=42)
    mask = {"Candidate answer.": "Candidate [MASKED]."}

    def mask_fn(text: str) -> tuple[str, bool]:
        if text in mask:
            return mask[text], False
        return text, False

    summary = run(tmp_path, [pair_row()], {"mistral": mistral}, mask_fn=mask_fn)
    assert summary["rows_ok"] == 1
    rendered = mistral.inputs[0][1]
    assert "Candidate [MASKED]." in rendered
    assert "Candidate answer." not in rendered
    lineage = read_jsonl(tmp_path / "lineage.jsonl")
    assert any("masked" in row.get("flags", []) for row in lineage)


def test_non_ok_pairs_excluded(tmp_path: Path) -> None:
    mistral = Judge(family="mistral", name="mistral", seed=42)
    summary = run(tmp_path, [pair_row(status="failed")], {"mistral": mistral})
    assert summary["rows_excluded"] == 1
    assert mistral.calls == []


def test_resume_idempotent(tmp_path: Path) -> None:
    mistral = Judge(family="mistral", name="mistral", seed=42)
    run(tmp_path, [pair_row()], {"mistral": mistral})
    calls = len(mistral.calls)
    run(tmp_path, [pair_row()], {"mistral": mistral})
    assert len(mistral.calls) == calls
    assert len(read_jsonl(tmp_path / "reviews.jsonl")) == 3


def test_c_resume_idempotent(tmp_path: Path) -> None:
    """Повторный обзор сравнения C не создаёт дубликатов оценок."""
    mistral = Judge(family="mistral", name="mistral", seed=42)
    pairs = [pair_row(), dict(pair_row(), pair_id="p2", candidate_id="cand2")]
    run(tmp_path, pairs, {"mistral": mistral}, comparisons=[comparison_row()])
    calls = len(mistral.calls)
    run(tmp_path, pairs, {"mistral": mistral}, comparisons=[comparison_row()])
    assert len(mistral.calls) == calls
    reviews = read_jsonl(tmp_path / "reviews.jsonl")
    c_reviews = [r for r in reviews if r["item_id"] == "comp1"]
    assert len(c_reviews) == 2  # два порядка на судью, без дублей


def test_stable_review_ids(tmp_path: Path) -> None:
    mistral = Judge(family="mistral", name="mistral", seed=42)
    run(tmp_path, [pair_row()], {"mistral": mistral})
    reviews = read_jsonl(tmp_path / "reviews.jsonl")
    expected = canonical_sha256(["review", "p1", "mistral", sha256("VIEW0"), "core", "RC"])
    assert any(r["review_id"] == expected for r in reviews)


def test_unknown_field_rejected(tmp_path: Path) -> None:
    mistral = Judge(family="mistral", name="mistral", seed=42)
    with pytest.raises(InvalidInputError):
        run(tmp_path, [dict(pair_row(), extra="x")], {"mistral": mistral})


def test_pending_pair_excluded_from_review(tmp_path: Path) -> None:
    mistral = Judge(family="mistral", name="mistral", seed=42)
    summary = run(
        tmp_path, [pair_row(status="pending")], {"mistral": mistral}
    )
    assert summary["rows_excluded"] == 1
    assert summary["rows_in"] == 0
    assert mistral.calls == []


def test_score_ten_accepted_as_boundary(tmp_path: Path) -> None:
    mistral = Judge(
        family="mistral", name="mistral", seed=42,
        verdict={"reason": "ok", "score": 10},
    )
    summary = run(tmp_path, [pair_row()], {"mistral": mistral})
    assert summary["rows_ok"] == 1


def test_reference_with_wrong_role_fails_pair(tmp_path: Path) -> None:
    mistral = Judge(family="mistral", name="mistral", seed=42)
    texts = texts_rows()
    for row in texts:
        if row["text_id"] == "ref1":
            row["role"] = "candidate"  # лексикографически меньше "reference"
    summary = run(tmp_path, [pair_row()], {"mistral": mistral}, texts=texts)
    assert summary["rows_failed"] == 1


def test_candidate_with_wrong_role_fails_pair(tmp_path: Path) -> None:
    mistral = Judge(family="mistral", name="mistral", seed=42)
    texts = texts_rows()
    for row in texts:
        if row["text_id"] == "cand1":
            row["role"] = "anchor"  # лексикографически меньше "candidate"
    summary = run(tmp_path, [pair_row()], {"mistral": mistral}, texts=texts)
    assert summary["rows_failed"] == 1


def test_score_zero_accepted_as_boundary(tmp_path: Path) -> None:
    mistral = Judge(
        family="mistral", name="mistral", seed=42,
        verdict={"reason": "ok", "score": 0},
    )
    summary = run(tmp_path, [pair_row()], {"mistral": mistral})
    assert summary["rows_ok"] == 1
