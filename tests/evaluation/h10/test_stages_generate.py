"""H10-D6a milestone 2: generate stage (A tasks → candidates, pairs, attempts)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from itersum.evaluation.h10.canonical import canonical_sha256
from itersum.evaluation.h10.errors import BudgetError, InvalidInputError
from itersum.evaluation.h10.providers import FakeProvider, TokenBudget
from itersum.evaluation.h10.stages import run_generate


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


TASK = {
    "task_id": "t1",
    "track": "A",
    "task": "grounded_qa",
    "language": "en",
    "domain": "science",
    "topic_id": "top1",
    "group_id": "g1",
    "split": "development",
    "instruction": "Answer the question.",
    "evidence_ids": ["e1", "e2"],
    "reference_id": "r1",
    "target_bin": "long",
    "provenance": "expert",
    "reserved": False,
}


def texts_for(tmp_path: Path) -> Path:
    rows = [
        {
            "text_id": "e1",
            "source_ids": ["s1"],
            "language": "en",
            "role": "source",
            "text": "Evidence one.",
            "sha256": sha256("Evidence one."),
            "sections": [],
            "lengths": {},
        },
        {
            "text_id": "e2",
            "source_ids": ["s2"],
            "language": "en",
            "role": "source",
            "text": "Evidence two.",
            "sha256": sha256("Evidence two."),
            "sections": [],
            "lengths": {},
        },
        {
            "text_id": "r1",
            "source_ids": ["s3"],
            "language": "en",
            "role": "reference",
            "text": "THE-SECRET-REFERENCE",
            "sha256": sha256("THE-SECRET-REFERENCE"),
            "sections": [],
            "lengths": {},
        },
    ]
    return write_jsonl(tmp_path, "texts.jsonl", rows)


def prompts() -> dict[str, Any]:
    return {"generator": {"en": "System EN", "ru": "System RU"}}


def budget() -> TokenBudget:
    return TokenBudget(
        ceiling=10.0, input_cap=100_000, output_cap=100_000, price_per_million=0.0
    )


def run(
    tmp_path: Path,
    tasks: list[dict[str, Any]],
    providers: dict[str, Any],
    **kwargs: Any,
) -> dict[str, int]:
    money = kwargs.pop("budget", budget())
    return run_generate(
        write_jsonl(tmp_path, "tasks.jsonl", tasks),
        texts_for(tmp_path),
        tmp_path,
        run_id="r1",
        providers=providers,
        prompts=prompts(),
        output_budgets={"long": 2048},
        budget=money,
        sleep=lambda _delay: None,
        **kwargs,
    )


def test_happy_path_two_tasks_two_generators(tmp_path: Path) -> None:
    tasks = [
        dict(TASK, task_id="t1"),
        dict(TASK, task_id="t2", instruction="Answer differently."),
    ]
    qwen = FakeProvider(role="generator", family="qwen", name="qwen", seed=42)
    gemma = FakeProvider(role="generator", family="gemma", name="gemma", seed=43)
    summary = run(tmp_path, tasks, {"qwen": qwen, "gemma": gemma})
    assert summary == {
        "rows_in": 4,
        "rows_ok": 4,
        "rows_excluded": 0,
        "rows_failed": 0,
        "rows_pending": 0,
    }
    pairs = read_jsonl(tmp_path / "pairs.jsonl")
    texts = read_jsonl(tmp_path / "texts.jsonl")
    assert len(pairs) == 4
    candidates = [row for row in texts if row["role"] == "candidate"]
    assert len(candidates) == 4
    for row in candidates:
        assert row["language"] == "en"
        assert row["sha256"] == sha256(str(row["text"]))
        assert row["lengths"] == {"chars": len(str(row["text"]))}
    for pair in pairs:
        assert pair["origin"] in {"qwen", "gemma"}
        assert pair["variant"] == "core"
        assert pair["status"] == "ok"
        assert pair["bin_ref"] == "long"
        assert pair["bin_cand"] == "long"


def test_rendered_prompt_uses_ordinals_and_hides_reference(tmp_path: Path) -> None:
    fake = FakeProvider(role="generator", family="qwen", name="qwen", seed=42)
    run(tmp_path, [TASK], {"qwen": fake})
    inputs = [text for _attempt, text in fake.inputs]
    assert len(inputs) == 1
    rendered = inputs[0]
    assert "Evidence one." in rendered
    assert "Evidence two." in rendered
    assert '"instruction":"Answer the question."' in rendered
    assert "THE-SECRET-REFERENCE" not in rendered
    assert "System EN" in rendered


def test_evidence_uses_ordinal_ids(tmp_path: Path) -> None:
    fake = FakeProvider(role="generator", family="qwen", name="qwen", seed=42)
    run(tmp_path, [TASK], {"qwen": fake})
    rendered = fake.inputs[0][1]
    user = json.loads(rendered.split("System EN", 1)[1].strip())
    assert [item["id"] for item in user["evidence"]] == ["1", "2"]


def test_fingerprint_parameters(tmp_path: Path) -> None:
    fake = FakeProvider(role="generator", family="qwen", name="qwen", seed=42)
    run(tmp_path, [TASK], {"qwen": fake})
    attempt = read_jsonl(tmp_path / "attempts.jsonl")[0]
    assert attempt["key"] == "t1:qwen"
    assert attempt["finish_reason"] == "stop"
    assert attempt["ok"] is True


def test_cell_unavailable_when_context_overflow(tmp_path: Path) -> None:
    fake = FakeProvider(role="generator", family="qwen", name="qwen", context_cap=10, seed=42)
    summary = run(tmp_path, [TASK], {"qwen": fake})
    assert summary["rows_failed"] == 1
    assert summary["rows_ok"] == 0
    assert fake.calls == []
    pairs = read_jsonl(tmp_path / "pairs.jsonl")
    assert pairs[0]["status"] == "failed"
    assert "cell unavailable" in str(pairs[0]["reason"])


def test_malformed_retries_once_then_ok(tmp_path: Path) -> None:
    fake = FakeProvider(
        role="generator", family="qwen", name="qwen", seed=42, script=("malformed",)
    )
    summary = run(tmp_path, [TASK], {"qwen": fake})
    assert summary["rows_ok"] == 1
    attempts = read_jsonl(tmp_path / "attempts.jsonl")
    assert [row["attempt"] for row in attempts] == [0, 1]
    assert attempts[0]["ok"] is False
    assert attempts[1]["ok"] is True


def test_truncation_counts_as_malformed(tmp_path: Path) -> None:
    class Truncating(FakeProvider):
        def __call__(
            self,
            attempt: int,
            fingerprint: Any,
            *,
            system: str | None = None,
            user: str = "",
        ) -> Any:
            result = super().__call__(attempt, fingerprint, system=system, user=user)
            if attempt == 0 and result.ok:
                from itersum.evaluation.h10.providers import ProviderResult

                return ProviderResult(True, "length", result.output, result.usage)
            return result

    fake = Truncating(role="generator", family="qwen", name="qwen", seed=42)
    summary = run(tmp_path, [TASK], {"qwen": fake})
    assert summary["rows_ok"] == 1
    attempts = read_jsonl(tmp_path / "attempts.jsonl")
    assert [row["attempt"] for row in attempts] == [0, 1]
    assert attempts[0]["finish_reason"] == "length"


def test_doubled_reserve_settled(tmp_path: Path) -> None:
    fake = FakeProvider(
        role="generator", family="qwen", name="qwen", seed=42, script=("malformed",)
    )
    money = budget()
    run(
        tmp_path,
        [TASK],
        {"qwen": fake},
        budget=money,
    )
    assert money.reserved_output == 2048  # попытка 0 удерживает ровно свой резерв выхода
    assert money.spent_input > 0  # успешная попытка 1 зачтена по фактическому расходу


def test_budget_exhaustion_stops(tmp_path: Path) -> None:
    fake = FakeProvider(role="generator", family="qwen", name="qwen", seed=42)
    money = TokenBudget(ceiling=10.0, input_cap=1, output_cap=1, price_per_million=0.0)
    with pytest.raises(BudgetError):
        run(tmp_path, [TASK], {"qwen": fake}, budget=money)


def test_refusal_flagged_in_lineage(tmp_path: Path) -> None:
    fake = FakeProvider(role="generator", family="qwen", name="qwen", seed=42)
    run(tmp_path, [TASK], {"qwen": fake}, flag_fn=lambda text: ["refusal"])
    lineage = read_jsonl(tmp_path / "lineage.jsonl")
    assert lineage[0]["flags"] == ["refusal"]
    assert lineage[0]["operation"] == "generate"
    pairs = read_jsonl(tmp_path / "pairs.jsonl")
    assert pairs[0]["status"] == "ok"


def test_send_not_cleared_blocks_external_provider(tmp_path: Path) -> None:
    fake = FakeProvider(
        role="generator", family="qwen", name="qwen", provider="routerai", seed=42
    )
    sources = [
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
            "send_ok": False,
            "redistribute_ok": True,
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
    ]
    summary = run_generate(
        write_jsonl(tmp_path, "tasks.jsonl", [TASK]),
        texts_for(tmp_path),
        tmp_path,
        run_id="r1",
        providers={"qwen": fake},
        prompts=prompts(),
        output_budgets={"long": 2048},
        budget=budget(),
        sleep=lambda _delay: None,
        sources=write_jsonl(tmp_path, "sources.jsonl", sources),
    )
    assert summary["rows_failed"] == 1
    assert fake.calls == []
    pairs = read_jsonl(tmp_path / "pairs.jsonl")
    assert pairs[0]["status"] == "failed"
    assert "not cleared for transmission" in str(pairs[0]["reason"])


@pytest.mark.parametrize("kind", ["cascade_vllm", "llama_server"])
def test_own_infrastructure_needs_no_send_ok(tmp_path: Path, kind: str) -> None:
    """Свой кластер и локальный GGUF — не внешние провайдеры (H10-D6a)."""
    fake = FakeProvider(role="generator", family="qwen", name="qwen", provider=kind, seed=42)
    sources = [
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
            "send_ok": False,
            "redistribute_ok": True,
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
            "send_ok": False,
            "redistribute_ok": True,
            "reviewer": "r",
            "review_ref": "r1",
            "raw_sha256": "0" * 64,
            "clean_sha256": "0" * 64,
        },
    ]
    summary = run_generate(
        write_jsonl(tmp_path, "tasks.jsonl", [TASK]),
        texts_for(tmp_path),
        tmp_path,
        run_id="r1",
        providers={"qwen": fake},
        prompts=prompts(),
        output_budgets={"long": 2048},
        budget=budget(),
        sleep=lambda _delay: None,
        sources=write_jsonl(tmp_path, "sources.jsonl", sources),
    )
    assert summary["rows_failed"] == 0
    assert len(fake.calls) == 1


def test_missing_evidence_is_pending(tmp_path: Path) -> None:
    task = dict(TASK, evidence_ids=["e1", "absent"])
    fake = FakeProvider(role="generator", family="qwen", name="qwen", seed=42)
    summary = run(tmp_path, [task], {"qwen": fake})
    assert summary["rows_pending"] == 1
    assert fake.calls == []
    pairs = read_jsonl(tmp_path / "pairs.jsonl")
    assert pairs[0]["status"] == "pending"


def test_missing_source_row_blocks_external_provider(tmp_path: Path) -> None:
    """Свидетельство без строки в sources считается недопущенным к передаче."""
    fake = FakeProvider(
        role="generator", family="qwen", name="qwen", provider="routerai", seed=42
    )
    sources = [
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
        }
    ]
    summary = run_generate(
        write_jsonl(tmp_path, "tasks.jsonl", [TASK]),
        texts_for(tmp_path),
        tmp_path,
        run_id="r1",
        providers={"qwen": fake},
        prompts=prompts(),
        output_budgets={"long": 2048},
        budget=budget(),
        sleep=lambda _delay: None,
        sources=write_jsonl(tmp_path, "sources.jsonl", sources),
    )
    assert summary["rows_failed"] == 1
    assert fake.calls == []


def test_unflagged_generation_writes_no_lineage(tmp_path: Path) -> None:
    fake = FakeProvider(role="generator", family="qwen", name="qwen", seed=42)
    run(tmp_path, [TASK], {"qwen": fake})
    assert not (tmp_path / "lineage.jsonl").exists() or not read_jsonl(
        tmp_path / "lineage.jsonl"
    )


def test_resume_skips_existing_ok_pairs(tmp_path: Path) -> None:
    fake = FakeProvider(role="generator", family="qwen", name="qwen", seed=42)
    run(tmp_path, [TASK], {"qwen": fake})
    calls_after_first = len(fake.calls)
    run(tmp_path, [TASK], {"qwen": fake})
    assert len(fake.calls) == calls_after_first
    assert len(read_jsonl(tmp_path / "pairs.jsonl")) == 1


def test_pair_and_text_ids_stable(tmp_path: Path) -> None:
    fake = FakeProvider(role="generator", family="qwen", name="qwen", seed=42)
    run(tmp_path, [TASK], {"qwen": fake})
    pairs = read_jsonl(tmp_path / "pairs.jsonl")
    candidates = [
        row for row in read_jsonl(tmp_path / "texts.jsonl") if row["role"] == "candidate"
    ]
    text_id = candidates[0]["text_id"]
    expected_text = canonical_sha256(["text", "candidate", [], sha256(str(candidates[0]["text"]))])
    assert text_id == expected_text
    assert pairs[0]["pair_id"] == canonical_sha256(["pair", "t1", "qwen", text_id])


def test_unknown_task_field_rejected(tmp_path: Path) -> None:
    task = dict(TASK, extra="nope")
    fake = FakeProvider(role="generator", family="qwen", name="qwen", seed=42)
    with pytest.raises(InvalidInputError):
        run(tmp_path, [task], {"qwen": fake})


def test_non_string_output_counts_as_malformed(tmp_path: Path) -> None:
    class DictGen(FakeProvider):
        def __call__(
            self,
            attempt: int,
            fingerprint: Any,
            *,
            system: str | None = None,
            user: str = "",
        ) -> Any:
            from itersum.evaluation.h10.providers import ProviderResult, Usage

            super().__call__(attempt, fingerprint, system=system, user=user)
            return ProviderResult(True, "stop", {"unexpected": "dict"}, Usage(1, 1))

    fake = DictGen(role="generator", family="qwen", name="qwen", seed=42)
    summary = run(tmp_path, [TASK], {"qwen": fake})
    assert summary["rows_failed"] == 1
    attempts = read_jsonl(tmp_path / "attempts.jsonl")
    assert len(attempts) == 2
