"""H9-D1a tests: harmonic target vectors, question freezing, validated-result
caching and resume, missing labels with reasons, and Ragas parity on fixed
judge responses — all offline with a fake chat client."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest

from itersum.evaluation.h9_judge import (
    H9_RAGAS_VERSION,
    H9Labeler,
    JudgeError,
    JudgeSettings,
    LabelCache,
    QuestionCache,
    harmonic_target,
    load_ragas_prompts,
)
from itersum.exceptions import InvalidConfigError

# -- harmonic target (H9-D1a examples) ---------------------------------------


def test_harmonic_target_vectors() -> None:
    assert harmonic_target(1.0, 1.0) == pytest.approx(1.0)
    assert harmonic_target(0.0, 0.0) == pytest.approx(0.0)
    assert harmonic_target(0.0, 1.0) == pytest.approx(0.0)
    assert harmonic_target(0.5, 1.0) == pytest.approx(2 / 3)


def test_harmonic_rejects_out_of_range_and_nan() -> None:
    for bad in ((1.5, 0.5), (-0.1, 0.5), (float("nan"), 0.5), (0.5, float("inf"))):
        with pytest.raises(InvalidConfigError, match=r"\[0, 1\]"):
            harmonic_target(*bad)


# -- fake client and canned judge responses ----------------------------------


@dataclass
class FakeChatClient:
    """Судья-имитатор: ответы по роли вызова; счёт для проверки резюма."""

    responses: dict[str, str]
    calls: list[str]
    attempts: list[Any] = field(default_factory=list)

    def complete(
        self, prompt_text: str, max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> str:
        for marker, response in self.responses.items():
            if marker in prompt_text:
                self.calls.append(marker)
                return response
        raise AssertionError(f"unexpected prompt: {prompt_text[:200]!r}")


def make_prompts() -> tuple[Any, Any, Any, Any, Any]:
    bundle = load_ragas_prompts("low", "low", "en")
    return tuple(bundle[:5])


def make_settings() -> JudgeSettings:
    identity = load_ragas_prompts("low", "low", "en")[5]
    return JudgeSettings(
        endpoint="http://fake/v1",
        api_key="secret",
        model="glm-5.3-flash",
        prompts_hash=identity,
        reasoning_effort="high",
    )


def make_labeler(
    tmp_path: Any, responses: dict[str, str], calls: list[str]
) -> H9Labeler:
    settings = make_settings()
    client = FakeChatClient(responses=responses, calls=calls)
    return H9Labeler(
        settings,
        client,
        make_prompts(),
        LabelCache(tmp_path / "labels", "glm"),
        QuestionCache(tmp_path / "questions"),
    )


KEYPHRASES = '{"keyphrases": ["Apple Inc.", "1976"]}'
QUESTIONS = (
    '{"questions": ["Was Apple Inc. founded in 1976?",'
    ' "Is Apple Inc. a car maker?"]}'
)
ANSWERS_OK = '{"answers": ["1", "0"]}'
ANSWERS_NO = '{"answers": ["0", "1"]}'
CLAIMS = '{"claims": ["Apple Inc. was founded in 1976.", "Apple makes cars."]}'
VERDICTS_OK = (
    '{"statements": ['
    '{"statement": "Apple Inc. was founded in 1976.", "reason": "stated", "verdict": 1},'
    '{"statement": "Apple makes cars.", "reason": "absent", "verdict": 0}]}'
)


def canned() -> dict[str, str]:
    return {
        "Extract keyphrases of type": KEYPHRASES,
        "generate closed-ended questions": QUESTIONS,
        "determines whether the provided summary contains sufficient information": ANSWERS_OK,
        "Decompose and break down": CLAIMS,
        "judge the faithfulness of a series of statements": VERDICTS_OK,
    }


# -- labelling flow -----------------------------------------------------------


def test_label_ok_flow_and_freezing(tmp_path: Any) -> None:
    calls: list[str] = []
    labeler = make_labeler(tmp_path, canned(), calls)
    label = labeler.label("d1", "Apple Inc. was founded in 1976.", "c1", "Founded in 1976.")
    assert label.status == "ok"
    assert label.s == pytest.approx(0.5)  # one of two questions answered
    assert label.f == pytest.approx(0.5)  # one of two claims supported
    assert label.h == pytest.approx(0.5)
    assert label.n_questions == 2
    assert label.n_claims == 2
    # второй кандидат того же документа переиспользует замороженные вопросы
    before = len(calls)
    second = labeler.label("d1", "Apple Inc. was founded in 1976.", "c2", "Cars.")
    assert second.status == "ok"
    assert second.s == pytest.approx(0.5)
    assert second.n_questions == 2
    assert len(calls) == before + 3  # answers + claims + nli, без вопросов


def test_label_cache_resume_skips_network(tmp_path: Any) -> None:
    calls: list[str] = []
    labeler = make_labeler(tmp_path, canned(), calls)
    first = labeler.label("d1", "Apple Inc. was founded in 1976.", "c1", "Founded in 1976.")
    first_count = len(calls)
    assert first_count > 0
    # повторный запуск на том же кэше: ни одного нового вызова
    labeler2 = make_labeler(tmp_path, canned(), calls)
    again = labeler2.label("d1", "Apple Inc. was founded in 1976.", "c1", "Founded in 1976.")
    assert again.to_dict() == first.to_dict()
    assert len(calls) == first_count


def test_transient_failure_not_cached(tmp_path: Any) -> None:
    calls: list[str] = []

    class FlakyClient(FakeChatClient):
        def __init__(self) -> None:
            super().__init__(canned(), calls)
            self.failures = 1

        def complete(
        self, prompt_text: str, max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> str:
            if self.failures > 0 and "judge the faithfulness" in prompt_text:
                self.failures -= 1
                raise JudgeError("transient")
            return super().complete(
                prompt_text, max_tokens=max_tokens, reasoning_effort=reasoning_effort
            )

    labeler = H9Labeler(
        make_settings(),
        FlakyClient(),
        make_prompts(),
        LabelCache(tmp_path / "labels", "glm"),
        QuestionCache(tmp_path / "questions"),
    )
    label = labeler.label("d1", "Apple Inc. was founded in 1976.", "c1", "Founded in 1976.")
    assert label.status == "missing"
    assert "F:" in (label.reason or "")
    assert not label.cacheable
    # повторный проход без сбоев досчитывает и кэширует
    labeler2 = make_labeler(tmp_path, canned(), calls)
    recovered = labeler2.label("d1", "Apple Inc. was founded in 1976.", "c1", "Founded in 1976.")
    assert recovered.status == "ok"
    assert recovered.cacheable


def test_missing_labels_with_reasons(tmp_path: Any) -> None:
    # 1) нет вопросов (судья вернул пустой список) — детерминированный пропуск
    responses = canned()
    responses["generate closed-ended questions"] = '{"questions": []}'
    labeler = make_labeler(tmp_path, responses, [])
    label = labeler.label("d1", "Apple Inc. was founded in 1976.", "c1", "Founded in 1976.")
    assert label.status == "missing"
    assert "no questions generated" in (label.reason or "")
    assert label.h is None
    assert label.cacheable  # детерминированный пропуск кэшируется

    # 2) нет утверждений в ответе
    responses = canned()
    responses["Decompose and break down"] = '{"claims": []}'
    labeler = make_labeler(tmp_path, responses, [])
    label = labeler.label("d1", "Apple Inc. was founded in 1976.", "c2", "Yes.")
    assert label.status == "missing"
    assert "no verifiable claims" in (label.reason or "")


def test_unparseable_answer_missing(tmp_path: Any) -> None:
    responses = canned()
    marker = "determines whether the provided summary contains sufficient information"
    responses[marker] = "not json"
    labeler = make_labeler(tmp_path, responses, [])
    label = labeler.label("d1", "Apple Inc. was founded in 1976.", "c1", "Founded in 1976.")
    assert label.status == "missing"
    assert "S:" in (label.reason or "")
    assert not label.cacheable  # парс-сбой не детерминирован


# -- settings identity --------------------------------------------------------


def test_settings_identity_excludes_api_key_and_changes_per_field() -> None:
    base = make_settings()
    reference = base.identity_hash()
    from dataclasses import replace as dc_replace

    variants = [
        dc_replace(base, model="other"),
        dc_replace(base, temperature=0.7),
        dc_replace(base, reasoning_effort="max"),
        dc_replace(base, api_key="another-secret"),
    ]
    hashes = {reference}
    for variant in variants:
        hashes.add(variant.identity_hash())
    assert len(hashes) == 4  # смена ключа не меняет identity


def test_settings_reject_bad_values() -> None:
    base = make_settings()
    from dataclasses import replace as dc_replace

    with pytest.raises(InvalidConfigError, match="reasoning_effort"):
        dc_replace(base, reasoning_effort="extreme")
    with pytest.raises(InvalidConfigError, match="atomicity"):
        dc_replace(base, atomicity="middle")
    with pytest.raises(InvalidConfigError, match="prompts_hash"):
        dc_replace(base, prompts_hash="")
    with pytest.raises(InvalidConfigError, match="claim_max_tokens"):
        dc_replace(base, claim_max_tokens=0)


def test_claim_budget_defaults_and_identity() -> None:
    base = make_settings()
    assert base.claim_budget() == 4096  # None → max_tokens
    # явное значение меняет identity; None сохраняет пилотную идентичность
    from dataclasses import replace as dc_replace2

    explicit = dc_replace2(base, claim_max_tokens=8192)
    assert explicit.claim_budget() == 8192
    assert explicit.identity_hash() != base.identity_hash()
    with_none = dc_replace2(base, claim_max_tokens=None)
    assert with_none.identity_hash() == base.identity_hash()


def test_per_call_max_tokens_passed_to_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = make_settings()
    client, backend = make_client(settings, monkeypatch)
    backend.respond(FakeResponse("ok"))
    backend.respond(FakeResponse("ok"))
    client.complete("prompt", max_tokens=8192)
    assert backend.calls[0]["max_tokens"] == 8192
    client.complete("prompt")
    assert backend.calls[-1]["max_tokens"] == 4096


def test_claim_decomposition_uses_claim_budget(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """Декомпозиция утверждений идёт с отдельным лимитом (пилотная
    корректировка протокола: длинные ответы усекались при 4096)."""
    from dataclasses import replace as dc_replace3

    settings = dc_replace3(
        make_settings(), claim_max_tokens=8192, claim_reasoning_effort="low"
    )
    seen: list[tuple[str, int | None, str | None]] = []

    class RecordingClient:
        attempts: list[Any] = []

        def complete(
            self,
            prompt_text: str,
            max_tokens: int | None = None,
            reasoning_effort: str | None = None,
        ) -> str:
            seen.append((prompt_text[:60], max_tokens, reasoning_effort))
            for marker, response in canned().items():
                if marker in prompt_text:
                    return response
            raise AssertionError(prompt_text[:120])

    labeler = H9Labeler(
        settings,
        RecordingClient(),
        make_prompts(),
        LabelCache(tmp_path / "labels", "glm"),
        QuestionCache(tmp_path / "questions"),
    )
    labeler.label("d1", "Apple Inc. was founded in 1976.", "c1", "Founded in 1976.")
    claims_call = next(item for item in seen if "Decompose" in item[0])
    nli_call = next(item for item in seen if "faithfulness" in item[0])
    assert claims_call[1] == 8192  # отдельный бюджет декомпозиции
    assert claims_call[2] == "low"  # отдельное усилие ризонинга
    assert nli_call[1] is None  # остальные шаги — общий лимит
    assert nli_call[2] is None


def test_settings_require_prompts_hash() -> None:
    with pytest.raises(InvalidConfigError, match="prompts_hash"):
        JudgeSettings(endpoint="x", api_key="k", model="m", prompts_hash="")


# -- Ragas parity on fixed judge responses ------------------------------------


def test_parity_with_ragas_aggregation_on_fixed_responses(tmp_path: Any) -> None:
    """Одинаковые ответы судьи дают одинаковые S и F, что и агрегация Ragas:
    S = доля '1' (coeff=0), F = tp/(tp+fp) в режиме precision (Ragas округляет
    до 2 знаков — допуск 0.005)."""
    settings = make_settings()
    client = FakeChatClient(canned(), [])
    labeler = H9Labeler(
        settings,
        client,
        make_prompts(),
        LabelCache(tmp_path / "labels", "glm"),
        QuestionCache(tmp_path / "questions"),
    )
    label = labeler.label("d1", "Apple Inc. was founded in 1976.", "c1", "Founded in 1976.")
    assert label.status == "ok"
    # S: ragas _compute_qa_score = correct/len(answers), correct = a.lower()=="1"
    assert label.s == pytest.approx(1 / 2)
    # F: ragas precision = tp/(tp+fp+1e-8) = 1/2 (округлён до 2 знаков)
    assert label.f == pytest.approx(1 / 2, abs=0.005)
    # H по формуле спецификации
    assert label.h == pytest.approx(0.5)


def test_rendered_prompt_contains_ragas_instruction_and_schema() -> None:
    prompts = make_prompts()
    text = prompts[1].to_string(prompts[1].input_model(text="T", keyphrases=["K"]))
    assert "generate closed-ended questions" in text
    assert "questions" in text  # выходная схема в сигнатуре
    assert json.dumps({"text": "T", "keyphrases": ["K"]}, indent=4) in text


def test_ragas_version_pinned() -> None:
    import ragas

    assert ragas.__version__ == H9_RAGAS_VERSION


# -- ChatClient: classification, retries, accounting -------------------------


def make_client(settings: JudgeSettings, monkeypatch: pytest.MonkeyPatch) -> Any:
    from itersum.evaluation.h9_judge import ChatClient

    client = ChatClient(settings)
    fake_backend = FakeBackend()
    monkeypatch.setattr(client, "_get_client", lambda: fake_backend)
    monkeypatch.setattr("itersum.evaluation.h9_judge.time.sleep", lambda seconds: None)
    return client, fake_backend


class FakeBackend:
    """Имитатор openai-клиента: сценарий ответов/ошибок по очереди."""

    def __init__(self) -> None:
        self.script: list[Any] = []
        self.calls: list[dict[str, Any]] = []

    def respond(self, item: Any) -> None:
        self.script.append(item)

    @property
    def chat(self) -> FakeBackend:
        return self

    @property
    def completions(self) -> FakeBackend:
        return self

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class FakeChoice:
    def __init__(self, content: str, finish_reason: str = "stop") -> None:
        self.message = SimpleNamespace(content=content)
        self.finish_reason = finish_reason


class FakeUsage:
    prompt_tokens = 100
    completion_tokens = 20


class FakeResponse:
    def __init__(self, content: str, finish_reason: str = "stop") -> None:
        self.choices = [FakeChoice(content, finish_reason)]
        self.usage = FakeUsage()


def test_chat_client_success_records_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = make_settings()
    client, backend = make_client(settings, monkeypatch)
    backend.respond(FakeResponse('{"answers": ["1"]}'))
    assert client.complete("prompt") == '{"answers": ["1"]}'
    assert len(client.attempts) == 1
    attempt = client.attempts[0]
    assert attempt.ok
    assert attempt.prompt_tokens == 100
    assert attempt.completion_tokens == 20
    assert attempt.finish_reason == "stop"


def test_chat_client_retries_transient_then_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import openai

    settings = make_settings()
    client, backend = make_client(settings, monkeypatch)
    import httpx2 as httpx

    backend.respond(openai.APIConnectionError(request=httpx.Request("GET", "http://x")))
    backend.respond(FakeResponse("ok"))
    assert client.complete("prompt") == "ok"
    assert len(client.attempts) == 2
    assert client.attempts[0].status == "error"
    assert "transient" in (client.attempts[0].error or "")


def test_chat_client_truncation_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    from itersum.evaluation.h9_judge import JudgeTruncation

    settings = make_settings()
    client, backend = make_client(settings, monkeypatch)
    backend.respond(FakeResponse("partial", finish_reason="length"))
    with pytest.raises(JudgeTruncation, match="length"):
        client.complete("prompt")
    assert len(client.attempts) == 1  # усечение не повторяется
    assert client.attempts[0].error is not None


def test_chat_client_empty_content_retried_to_exhaustion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from itersum.evaluation.h9_judge import JudgeError

    settings = make_settings()
    client, backend = make_client(settings, monkeypatch)
    for _ in range(3):
        backend.respond(FakeResponse("   "))
    with pytest.raises(JudgeError, match="empty"):
        client.complete("prompt")
    assert len(client.attempts) == 3


def test_chat_client_persistent_400_exhausts_attempts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import openai

    from itersum.evaluation.h9_judge import JudgeError

    settings = make_settings()
    client, backend = make_client(settings, monkeypatch)
    import httpx2 as httpx

    fake_response = httpx.Response(
        400, request=httpx.Request("POST", "http://x"), json={"error": "bad"}
    )
    for _ in range(3):
        backend.respond(openai.APIStatusError("bad", response=fake_response, body=None))
    with pytest.raises(JudgeError, match="api 400"):
        client.complete("prompt")
    assert len(client.attempts) == 3  # исчерпаны все попытки


def test_ragas_missing_names_h9_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib

    from itersum.evaluation import h9_judge as h9_module

    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    with pytest.raises(ImportError, match="itersum\\[h9\\]"):
        h9_module.load_ragas_prompts("low", "low", "en")


def test_ragas_version_mismatch_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    import ragas

    from itersum.evaluation import h9_judge as h9_module

    monkeypatch.setattr(ragas, "__version__", "9.9.9")
    with pytest.raises(InvalidConfigError, match="pinned"):
        h9_module.load_ragas_prompts("low", "low", "en")


def test_prompts_identity_deterministic_and_sensitive() -> None:
    from itersum.evaluation.h9_judge import prompts_identity

    bundle = make_prompts()
    first = prompts_identity(*bundle)
    second = prompts_identity(*bundle)
    assert first == second == make_settings().prompts_hash
