"""D1 tests: candidate generation, rejection, recovery, AllCandidatesRejectedError."""

import json
from collections.abc import Callable
from typing import cast

import httpx2 as httpx
import pytest
from tests.helpers import chat_body, make_client_cfg, make_transport

from itersum.config import SummarizerConfig
from itersum.core.chunker import Chunk
from itersum.core.selector import CandidateSelector, reject_candidate
from itersum.core.summarizer import IterativeSummarizer
from itersum.exceptions import AllCandidatesRejectedError, InvalidConfigError
from itersum.infra.client import CachedAsyncOpenAI
from itersum.infra.tokens import TokenCounter

COUNTER = TokenCounter(model_name="gpt-4o-mini")


def make_config(**overrides: object) -> SummarizerConfig:
    values: dict[str, object] = {
        "max_input_tokens": 4096,
        "client": make_client_cfg(),
        "language": "en",
        "n_candidates": 1,
        "n_candidates_final": 1,
    }
    values.update(overrides)
    return SummarizerConfig(**values)  # type: ignore[arg-type]


def text_with_tokens(target: int) -> str:
    count = COUNTER.count
    repeats = target
    while count("слово " * repeats) > target:
        repeats -= 1
    while count("слово " * repeats) < target:
        repeats += 1
    text = "слово " * repeats
    assert count(text) == target
    return text


def messages() -> list[dict[str, str]]:
    return [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "payload"},
    ]


def make_selector(
    config: SummarizerConfig, texts: list[str]
) -> tuple[CandidateSelector, list[float]]:
    """A selector whose transport answers with `texts` in order; captures temperatures."""
    temperatures: list[float] = []
    index = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal index
        temperatures.append(cast(float, json.loads(request.content)["temperature"]))
        text = texts[index % len(texts)]
        index += 1
        return httpx.Response(200, json=chat_body(text))

    client = CachedAsyncOpenAI(config.client, http_client=make_transport(handler))
    return CandidateSelector(config, client, COUNTER.count, "en"), temperatures


class TestRejection:
    @pytest.mark.parametrize(
        ("text", "reason"),
        [
            ("", "empty"),
            ("   \n", "empty"),
            ("Итог. Итог. Итог.", "repeated-final-sentence"),
            ("Итог. Итог. Итог. Итог.", "repeated-final-sentence"),
            ("Раз. Итог. Итог. Итог.", "repeated-final-sentence"),
        ],
    )
    def test_defective_candidates(self, text: str, reason: str) -> None:
        assert reject_candidate(text, 512, COUNTER.count) == reason

    def test_two_repetitions_pass(self) -> None:
        assert reject_candidate("Итог. Итог.", 512, COUNTER.count) is None
        assert reject_candidate("Раз. Итог. Итог.", 512, COUNTER.count) is None
        # a lexicographically smaller earlier sentence must not extend the run
        assert reject_candidate("Ба. Итог. Итог.", 512, COUNTER.count) is None

    def test_exact_completion_limit_is_truncation(self) -> None:
        config = make_config()  # max_completion_tokens = 512
        assert (
            reject_candidate(text_with_tokens(512), config.max_completion_tokens, COUNTER.count)
            == "truncated"
        )
        assert (
            reject_candidate(text_with_tokens(511), config.max_completion_tokens, COUNTER.count)
            is None
        )

    def test_valid_candidate_passes(self) -> None:
        assert reject_candidate("Краткое саммари.", 512, COUNTER.count) is None

    def test_candidate_result_is_immutable(self) -> None:
        from itersum.core.selector import CandidateResult

        result = CandidateResult(text="t", retried=False, completions=(), rejected=())
        with pytest.raises(AttributeError):
            result.text = "changed"  # type: ignore[misc]


class TestSelector:
    async def test_cyclic_temperatures_visible_through_rejected(self) -> None:
        config = make_config(n_candidates=5, sampling_temperatures=(0.3, 0.7))
        selector, temperatures = make_selector(config, ["", "Итог. Итог. Итог.", "итог."])
        result = await selector.select(messages(), config.temperatures_for(5))
        # full generation (D4): all five candidates are generated, cycling
        assert temperatures == [0.3, 0.7, 0.3, 0.7, 0.3]
        assert result.text == "итог."
        assert result.retried is False
        assert result.rejected == (
            "empty",
            "repeated-final-sentence",
            "empty",
            "repeated-final-sentence",
        )
        assert len(result.completions) == 5

    async def test_empty_candidate_is_rejected(self) -> None:
        config = make_config(n_candidates=3)
        selector, _ = make_selector(config, ["", "итог."])
        result = await selector.select(messages(), config.temperatures_for(3))
        assert result.text == "итог."
        assert result.rejected == ("empty", "empty")  # candidates 1 and 3
        assert len(result.completions) == 3

    async def test_usage_counts_rejected_candidates(self) -> None:
        config = make_config(n_candidates=3)
        selector, _ = make_selector(config, ["", "Итог. Итог. Итог.", "итог."])
        result = await selector.select(messages(), config.temperatures_for(3))
        assert result.text == "итог."
        assert result.rejected == ("empty", "repeated-final-sentence")
        assert len(result.completions) == 3

    async def test_final_accepts_cap_hit_with_warning(self) -> None:
        config = make_config(n_candidates=1)
        selector, _ = make_selector(config, [text_with_tokens(512)])
        result = await selector.select(messages(), config.temperatures_for(1), final=True)
        assert result.text == text_with_tokens(512)
        assert result.rejected == ()
        assert result.warnings == (
            "final summary reached the completion limit (512 tokens); "
            "the output may be truncated",
        )

    async def test_final_false_rejects_cap_hit(self) -> None:
        config = make_config(n_candidates=1)
        selector, temperatures = make_selector(config, [text_with_tokens(512), "итог."])
        result = await selector.select(messages(), config.temperatures_for(1))
        # не финальная свёртка: обрыв — брак, далее восстановление
        assert result.text == "итог."
        assert result.retried is True
        assert result.rejected == ("truncated",)
        assert result.warnings == ()
        assert temperatures == [0.3, 0.2]

    async def test_all_rejected_raises(self) -> None:
        config = make_config(n_candidates=2)
        selector, temperatures = make_selector(config, ["", "Итог. Итог. Итог."])
        with pytest.raises(AllCandidatesRejectedError, match="empty"):
            await selector.select(messages(), config.temperatures_for(2))
        # two candidates at the configured temperatures + one recovery at 0.2
        assert temperatures == [0.3, 0.7, 0.2]

    async def test_recovery_after_rejection(self) -> None:
        config = make_config(n_candidates=3)
        selector, temperatures = make_selector(config, ["", "Итог. Итог. Итог.", "", "итог."])
        result = await selector.select(messages(), config.temperatures_for(3))
        assert result.text == "итог."
        assert result.retried is True
        assert temperatures == [0.3, 0.7, 1.0, 0.2]

    async def test_n1_rejects_and_recovers(self) -> None:
        config = make_config(n_candidates=1)
        selector, temperatures = make_selector(config, ["", "итог."])
        result = await selector.select(messages(), config.temperatures_for(1))
        assert result.text == "итог."
        assert result.retried is True
        assert temperatures == [0.3, 0.2]


class TestEngineIntegration:
    async def test_process_level_uses_n_candidates(self) -> None:
        requests = 0

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal requests
            requests += 1
            # per chunk: empty, valid, empty -> exactly one accepted candidate
            if requests % 3 == 1:
                return httpx.Response(200, json=chat_body(""))
            if requests % 3 == 0:
                return httpx.Response(200, json=chat_body(""))
            return httpx.Response(200, json=chat_body("итог."))

        config = make_config(n_candidates=3)
        client = CachedAsyncOpenAI(config.client, http_client=make_transport(handler))
        engine = IterativeSummarizer(config, client=client)
        chunks = [
            Chunk(index=0, text="Первый.", start=0, end=7, position="beginning"),
            Chunk(index=1, text="Второй.", start=7, end=14, position="end"),
        ]
        result = await engine.process_level(chunks, level=0)
        assert requests == 6  # 2 chunks x 3 candidates, full generation
        assert [summary.text for summary in result.summaries] == ["итог.", "итог."]
        assert result.usage.requests == 6

    async def test_final_fold_uses_n_candidates_final(self) -> None:
        requests = 0

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal requests
            requests += 1
            # only the second candidate is accepted
            if requests == 2:
                return httpx.Response(200, json=chat_body("итог."))
            return httpx.Response(200, json=chat_body(""))

        config = make_config(n_candidates_final=3)
        client = CachedAsyncOpenAI(config.client, http_client=make_transport(handler))
        engine = IterativeSummarizer(config, client=client)
        result = await engine.summarize("Короткий текст.")
        assert requests == 3  # full generation; one accepted -> no scoring
        assert result.text == "итог."
        assert result.usage.requests == 3


class FakeComposite:
    """Scripted composite scorer; records every scored batch (D4 tests)."""

    def __init__(self, scripted: list[tuple[float, float, float]]) -> None:
        self._scripted = scripted
        self.calls = 0
        self.texts: list[list[str]] = []

    async def score_batch(self, texts: list[str]) -> list[tuple[float, float, float]]:
        self.calls += 1
        self.texts.append(texts)
        return self._scripted[: len(texts)]


def make_selector_with_composite(
    config: SummarizerConfig, texts: list[str], composite: FakeComposite
) -> CandidateSelector:
    async def handler(request: httpx.Request) -> httpx.Response:
        index = len(handler.served)  # type: ignore[attr-defined]
        handler.served.append(texts[index % len(texts)])  # type: ignore[attr-defined]
        return httpx.Response(200, json=chat_body(handler.served[-1]))  # type: ignore[attr-defined]

    handler.served = []  # type: ignore[attr-defined]
    client = CachedAsyncOpenAI(config.client, http_client=make_transport(handler))
    return CandidateSelector(config, client, COUNTER.count, "en", composite=composite)


class TestCompositeSelection:
    async def test_scoring_requires_the_extra_when_needed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import importlib.util

        monkeypatch.setattr(importlib.util, "find_spec", lambda name, package=None: None)
        config = make_config(n_candidates=3)
        selector, _ = make_selector(config, ["a.", "b.", "c."])
        with pytest.raises(InvalidConfigError, match=r"\[scoring\]"):
            await selector.select(messages(), config.temperatures_for(3))

    async def test_winner_by_maximum_composite(self) -> None:
        config = make_config(n_candidates=3)
        composite = FakeComposite([(0.5, 0.5, 0.2), (0.6, 0.6, 0.9), (0.4, 0.4, 0.5)])
        selector = make_selector_with_composite(config, ["a.", "b.", "c."], composite)
        result = await selector.select(messages(), config.temperatures_for(3))
        assert result.text == "b."
        assert result.scores[1][3] == pytest.approx(0.9)

    async def test_tie_resolves_to_lower_temperature(self) -> None:
        config = make_config(n_candidates=3, sampling_temperatures=(0.3, 0.7, 1.0))
        # max composite tied between candidates 0 and 1
        composite = FakeComposite([(0.5, 0.5, 0.7), (0.5, 0.5, 0.7), (0.5, 0.5, 0.2)])
        selector = make_selector_with_composite(config, ["a.", "b.", "c."], composite)
        result = await selector.select(messages(), config.temperatures_for(3))
        assert result.text == "a."  # the first (lowest temperature) of the tied pair
        assert result.scores[0] == (0.3, 0.5, 0.5, 0.7)

    async def test_n1_skips_scoring(self) -> None:
        config = make_config(n_candidates=1)

        class ExplodingComposite:
            async def score_batch(self, texts: list[str]) -> list[tuple[float, float, float]]:
                raise AssertionError("scoring must be skipped for N=1")

        selector = make_selector_with_composite(
            config,
            ["a."],
            ExplodingComposite(),  # type: ignore[arg-type]
        )
        result = await selector.select(messages(), config.temperatures_for(1))
        assert result.text == "a."
        assert result.scores == ()

    async def test_rejected_candidates_are_not_scored(self) -> None:
        config = make_config(n_candidates=3)
        composite = FakeComposite([(0.5, 0.5, 0.8), (0.5, 0.5, 0.2)])
        selector = make_selector_with_composite(config, ["", "b.", "c."], composite)
        result = await selector.select(messages(), config.temperatures_for(3))
        assert composite.texts == [["b.", "c."]]
        assert result.text == "b."

    async def test_completion_order_does_not_affect_the_winner(self) -> None:
        config = make_config(n_candidates=3)
        composite = FakeComposite([(0.5, 0.5, 0.1), (0.5, 0.5, 0.9), (0.5, 0.5, 0.4)])
        texts = ["a.", "b.", "c."]
        served: list[str] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            import asyncio

            index = len(served)
            served.append(texts[index % len(texts)])
            text = served[-1]
            # the last candidate answers first, the first one last
            delays = {0: 0.02, 1: 0.01, 2: 0.0}
            await asyncio.sleep(delays[index % 3])
            return httpx.Response(200, json=chat_body(text))

        client = CachedAsyncOpenAI(config.client, http_client=make_transport(handler))
        selector = CandidateSelector(config, client, COUNTER.count, "en", composite=composite)
        result = await selector.select(messages(), config.temperatures_for(3))
        assert result.text == "b."  # determined by scores, not by completion order


def user_payload(request: httpx.Request) -> str:
    body = json.loads(request.content)
    messages = cast(list[dict[str, object]], body["messages"])
    return cast(str, messages[1]["content"])


class TestRejectionAccounting:
    async def test_select_accounts_accepted_and_rejected(self) -> None:
        config = make_config(n_candidates=2)
        served = ["", "ok."]

        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=chat_body(served.pop(0)))

        client = CachedAsyncOpenAI(config.client, http_client=make_transport(handler))
        selector = CandidateSelector(config, client, COUNTER.count, "en")
        result = await selector.select(messages(), config.temperatures_for(2))
        assert result.accepted == 1
        assert result.rejected == ("empty",)

    async def test_recovery_round_counts_zero_accepted(self) -> None:
        config = make_config(n_candidates=2)
        served = ["", "", "recovered."]

        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=chat_body(served.pop(0)))

        client = CachedAsyncOpenAI(config.client, http_client=make_transport(handler))
        selector = CandidateSelector(config, client, COUNTER.count, "en")
        result = await selector.select(messages(), config.temperatures_for(2))
        assert result.retried is True
        assert result.accepted == 0
        assert result.rejected == ("empty", "empty")

    async def test_process_level_usage_counts_rejections(self) -> None:
        config = make_config(n_candidates=2)
        served = ["", "итог."]

        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=chat_body(served.pop(0)))

        client = CachedAsyncOpenAI(config.client, http_client=make_transport(handler))
        engine = IterativeSummarizer(config, client=client)
        chunks = [
            Chunk(index=0, text="Первый.", start=0, end=7, position="beginning"),
        ]
        result = await engine.process_level(chunks, level=0)
        assert result.usage.rejected_candidates == 1
        assert result.usage.accepted_candidates == 1

    async def test_single_pass_usage_counts(self) -> None:
        config = make_config()  # n_candidates = n_candidates_final = 1
        served = ["итог."]

        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=chat_body(served.pop(0)))

        client = CachedAsyncOpenAI(config.client, http_client=make_transport(handler))
        engine = IterativeSummarizer(config, client=client)
        result = await engine.summarize("Короткий текст.")
        assert result.usage.rejected_candidates == 0
        assert result.usage.accepted_candidates == 1


class TestScoreReporting:
    async def test_process_level_reports_candidate_scores(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import itersum.core.summarizer as summarizer_module
        from itersum.core.selector import CandidateSelector as RealSelector

        config = make_config(n_candidates=2)
        fake_composite = FakeComposite([(0.5, 0.5, 0.6), (0.4, 0.4, 0.3)])

        def factory(
            config: SummarizerConfig,
            client: CachedAsyncOpenAI,
            counter: Callable[[str], int],
            language: str,
            composite: object = None,
        ) -> object:
            return RealSelector(config, client, counter, language, composite=fake_composite)

        monkeypatch.setattr(summarizer_module, "CandidateSelector", factory)

        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=chat_body("итог."))

        client = CachedAsyncOpenAI(config.client, http_client=make_transport(handler))
        engine = IterativeSummarizer(config, client=client)
        chunks = [
            Chunk(index=0, text="Первый.", start=0, end=7, position="beginning"),
        ]
        result = await engine.process_level(chunks, level=0)
        assert result.candidate_scores == (((0.3, 0.5, 0.5, 0.6), (0.7, 0.4, 0.4, 0.3)),)
