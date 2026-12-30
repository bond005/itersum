"""C3 tests: the hierarchy loop — termination, I2, depth, D2a/D2b, end-to-end I1."""

from pathlib import Path
from typing import cast

import httpx2 as httpx
import pytest
from tests.helpers import chat_body, make_client_cfg, make_transport

import itersum.core.summarizer as summarizer_module
from itersum.config import SummarizerConfig
from itersum.core.chunker import Chunk, ChunkPlanner, truncate_to_tokens
from itersum.core.summarizer import IterativeSummarizer, LevelResult, LevelSummary
from itersum.infra.client import CachedAsyncOpenAI
from itersum.infra.tokens import TokenCounter
from itersum.infra.tokens import ensure_budget as real_ensure_budget
from itersum.result import LevelUsage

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
    """Text of repeated words with exactly `target` tokens (self-calibrating)."""
    count = COUNTER.count
    repeats = target
    while count("слово " * repeats) > target:
        repeats -= 1
    while count("слово " * repeats) < target:
        repeats += 1
    text = "слово " * repeats
    assert count(text) == target
    return text


def text_with_exact_tokens(target: int) -> str:
    return text_with_tokens(target)


def usable_of(config: SummarizerConfig) -> int:
    return config.payload_usable(COUNTER)


def make_engine(config: SummarizerConfig, transport_text: str = "ИТОГ") -> IterativeSummarizer:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=chat_body(transport_text))

    client = CachedAsyncOpenAI(config.client, http_client=make_transport(handler))
    return IterativeSummarizer(config, client=client)


def patch_level(engine: IterativeSummarizer, summaries: list[str]) -> list[int]:
    """Replace process_level with a scripted fake; returns the call counter."""
    calls: list[int] = []

    async def fake(chunks: object, level: int, question: object = None) -> LevelResult:
        calls.append(level)
        return LevelResult(
            level=level,
            summaries=tuple(
                LevelSummary(chunk_index=index, text=text) for index, text in enumerate(summaries)
            ),
            usage=LevelUsage(level=level, requests=len(summaries)),
        )

    engine.process_level = fake  # type: ignore[method-assign]
    return calls


def test_token_counter_created_once_across_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The engine must reuse one TokenCounter (B3/E5 regression: the med
    runner gathered 1000 documents at once, and a counter per call loaded the
    HF tokenizer a thousand times — 15+ GB and repeated hub 429s)."""
    import asyncio

    engine = make_engine(make_config())
    real_counter = summarizer_module.TokenCounter
    made: list[int] = []

    class CountingCounter(real_counter):  # type: ignore[misc,valid-type]
        def __init__(self, *args: object, **kwargs: object) -> None:
            made.append(1)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(summarizer_module, "TokenCounter", CountingCounter)

    async def run() -> None:
        await engine.summarize("короткий текст")
        await engine.summarize("короткий текст")

    asyncio.run(run())
    assert len(made) == 1


# -- max_completion_tokens across the range (usable shift, engine behavior) --


def test_usable_shrinks_as_the_completion_cap_grows() -> None:
    """Поднятие лимита выхода уменьшает полезную нагрузку чанка: движок
    сам адаптируется к разным требованиям длины саммари."""
    config = make_config(max_input_tokens=16384)
    counter = summarizer_module.TokenCounter(
        backend=config.tokenizer.backend,
        tokenizer_name=config.tokenizer.name,
        model_name=config.client.model,
    )
    usable_by_cap = {}
    for cap in (64, 512, 1024, 4096):
        variant = make_config(max_input_tokens=16384, max_completion_tokens=cap)
        usable_by_cap[cap] = variant.payload_usable(counter)
    assert usable_by_cap[64] > usable_by_cap[512] > usable_by_cap[1024] > usable_by_cap[4096]
    # точная разница: рост лимита на Δ токенов уменьшает usable на Δ токенов
    assert usable_by_cap[64] - usable_by_cap[1024] == 1024 - 64


@pytest.mark.parametrize("cap", [64, 512, 1024, 4096])
def test_engine_runs_across_completion_caps(cap: int) -> None:
    import asyncio
    import json

    import httpx2 as httpx
    from tests.helpers import chat_body, make_transport

    bodies: list[dict[str, object]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json=chat_body("ИТОГ"))

    config = make_config(max_input_tokens=16384, max_completion_tokens=cap)
    client = CachedAsyncOpenAI(config.client, http_client=make_transport(handler))
    engine = IterativeSummarizer(config, client=client)
    asyncio.run(engine.summarize("короткий текст документа"))
    assert bodies
    assert all(body["max_tokens"] == cap for body in bodies)


@pytest.mark.parametrize("cap", [64, 512, 1024, 4096])
def test_multi_fold_run_respects_the_cap_at_every_level(cap: int) -> None:
    """Длинный текст (иерархия фолдов) при любом лимите выхода: движок
    завершается, каждый запрос несёт ровно заданный ``max_tokens`` — бюджет
    компенсируется уменьшением ``usable`` (A2), прорывов нет."""
    import asyncio
    import json

    import httpx2 as httpx
    from tests.helpers import chat_body, make_transport

    bodies: list[dict[str, object]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json=chat_body("ИТОГ"))

    config = make_config(max_input_tokens=16384, max_completion_tokens=cap)
    client = CachedAsyncOpenAI(config.client, http_client=make_transport(handler))
    engine = IterativeSummarizer(config, client=client)
    # текст длиннее usable даже при 4096-токенном лимите (usable ≈ 12 288)
    text = "Длинный абзац документа со смыслом и фактами. " * 1200
    result = asyncio.run(engine.summarize(text))
    assert result.text == "ИТОГ"
    assert len(bodies) > 1  # иерархия: больше одного запроса
    assert all(body["max_tokens"] == cap for body in bodies)


class TestTermination:
    async def test_merging_below_usable_finishes_with_final_fold(self) -> None:
        config = make_config()
        usable = usable_of(config)
        engine = make_engine(config)
        calls = patch_level(engine, ["кратко.", "кратко."])
        result = await engine.summarize(text_with_tokens(3 * usable))
        assert calls == [0]
        assert result.text == "ИТОГ"
        assert len(result.usage.per_level) == 2  # level 0 + final fold
        assert result.usage.per_level[-1].level == 1

    async def test_depth_limit_forces_the_final_fold(self) -> None:
        config = make_config(max_depth=2)
        usable = usable_of(config)
        engine = make_engine(config)
        calls: list[int] = []

        async def fake(chunks: object, level: int, question: object = None) -> LevelResult:
            calls.append(level)
            chunk_list = cast(list[Chunk], chunks)
            if level == 0:
                # two summaries, each within usable (no re-split), merged > usable
                texts = [text_with_tokens(round(0.95 * usable)) for _ in range(2)]
            else:
                # still > usable after merging, below the stagnation threshold
                texts = [
                    text_with_tokens(round(0.94 * COUNTER.count(chunk.text)))
                    for chunk in chunk_list
                ]
            return LevelResult(
                level=level,
                summaries=tuple(
                    LevelSummary(chunk_index=index, text=text) for index, text in enumerate(texts)
                ),
                usage=LevelUsage(level=level, requests=len(texts)),
            )

        engine.process_level = fake  # type: ignore[method-assign]
        result = await engine.summarize(text_with_tokens(3 * usable))
        assert calls == [0, 1]
        assert result.text == "ИТОГ"
        assert all("stagnation" not in warning for warning in result.warnings)
        assert len(result.usage.per_level) == 3  # levels 0, 1 + final fold


class TestStagnation:
    @pytest.mark.parametrize("ratio", [0.95, 0.96])
    async def test_weak_compression_forces_the_final_fold(self, ratio: float) -> None:
        config = make_config()
        usable = usable_of(config)
        source = text_with_tokens(3 * usable)
        n = COUNTER.count(source)
        engine = make_engine(config)
        calls = patch_level(engine, [text_with_tokens(round(n * ratio))])
        result = await engine.summarize(source)
        assert calls == [0]  # no second level
        assert any("stagnation" in warning for warning in result.warnings)

    async def test_six_percent_compression_continues(self) -> None:
        config = make_config()
        usable = usable_of(config)
        source = text_with_tokens(3 * usable)
        n = COUNTER.count(source)
        engine = make_engine(config)
        calls: list[int] = []

        async def fake(chunks: object, level: int, question: object = None) -> LevelResult:
            calls.append(level)
            if level == 0:
                texts = [text_with_tokens(round(n * 0.94))]
            else:
                texts = ["мало." for _ in cast(list[Chunk], chunks)]
            return LevelResult(
                level=level,
                summaries=tuple(
                    LevelSummary(chunk_index=index, text=text) for index, text in enumerate(texts)
                ),
                usage=LevelUsage(level=level, requests=len(texts)),
            )

        engine.process_level = fake  # type: ignore[method-assign]
        result = await engine.summarize(source)
        assert calls == [0, 1]  # the loop continued to level 1
        assert all("stagnation" not in warning for warning in result.warnings)

    async def test_growth_forces_the_final_fold(self) -> None:
        config = make_config()
        usable = usable_of(config)
        source = text_with_tokens(3 * usable)
        n = COUNTER.count(source)
        engine = make_engine(config)
        calls = patch_level(engine, [text_with_tokens(round(n * 1.1))])
        result = await engine.summarize(source)
        assert calls == [0]
        assert any("stagnation" in warning for warning in result.warnings)


class TestForcedFinalFlags:
    """E1-D6: structured markers of the forced reduction path."""

    async def test_natural_termination_leaves_flags_off(self) -> None:
        config = make_config()
        usable = usable_of(config)
        source = text_with_tokens(3 * usable)
        n = COUNTER.count(source)
        engine = make_engine(config)
        calls: list[int] = []

        async def fake(chunks: object, level: int, question: object = None) -> LevelResult:
            calls.append(level)
            if level == 0:
                texts = [text_with_tokens(round(n * 0.94))]
            else:
                texts = ["мало." for _ in cast(list[Chunk], chunks)]
            return LevelResult(
                level=level,
                summaries=tuple(
                    LevelSummary(chunk_index=index, text=text) for index, text in enumerate(texts)
                ),
                usage=LevelUsage(level=level, requests=len(texts)),
            )

        engine.process_level = fake  # type: ignore[method-assign]
        result = await engine.summarize(source)
        assert calls == [0, 1]
        assert result.forced_final is False
        assert result.input_truncated is False

    async def test_stagnation_sets_forced_final_and_truncation(self) -> None:
        config = make_config()
        usable = usable_of(config)
        source = text_with_tokens(3 * usable)
        n = COUNTER.count(source)
        engine = make_engine(config)
        calls = patch_level(engine, [text_with_tokens(round(n * 0.96))])
        result = await engine.summarize(source)
        assert calls == [0]
        assert result.forced_final is True
        assert result.input_truncated is True

    async def test_max_depth_sets_forced_final(self) -> None:
        config = make_config(max_depth=1)
        usable = usable_of(config)
        source = text_with_tokens(3 * usable)
        n = COUNTER.count(source)
        engine = make_engine(config)
        calls = patch_level(engine, [text_with_tokens(round(n * 0.94))])
        result = await engine.summarize(source)
        assert calls == [0]
        assert result.forced_final is True
        assert result.input_truncated is True

    async def test_single_pass_leaves_flags_off(self) -> None:
        config = make_config()
        engine = make_engine(config)
        result = await engine.summarize("короткий текст")
        assert result.forced_final is False
        assert result.input_truncated is False


class TestOverloadedSummary:
    async def test_overloaded_summary_is_hard_split_without_overlap(self) -> None:
        config = make_config()
        usable = usable_of(config)
        big = text_with_tokens(round(2.5 * usable))  # no punctuation
        engine = make_engine(config)
        calls: list[int] = []
        level1_chunks: list[list[Chunk]] = []

        async def fake(chunks: object, level: int, question: object = None) -> LevelResult:
            calls.append(level)
            if level == 0:
                summaries = [LevelSummary(chunk_index=0, text=big)]
            else:
                level1_chunks.append(cast(list[Chunk], chunks))
                summaries = [
                    LevelSummary(chunk_index=index, text="мало.")
                    for index in range(len(cast(list[Chunk], chunks)))
                ]
            return LevelResult(
                level=level,
                summaries=tuple(summaries),
                usage=LevelUsage(level=level, requests=len(summaries)),
            )

        engine.process_level = fake  # type: ignore[method-assign]
        result = await engine.summarize(text_with_tokens(3 * usable))
        assert calls == [0, 1]
        pieces = level1_chunks[0]
        assert len(pieces) >= 3
        for previous, current in zip(pieces, pieces[1:], strict=False):
            assert current.start == previous.end  # contiguous, no overlap
        for piece in pieces[:-1]:
            assert COUNTER.count(piece.text) == usable
        # positions recomputed over the assembled level
        assert pieces[0].position == "beginning"
        assert pieces[1].position == "middle"
        assert pieces[-1].position == "end"
        assert all(piece.level == 1 for piece in pieces)
        assert any("hard split" in warning for warning in result.warnings)


class TestEndToEndI1:
    async def test_every_prompt_respects_i1_through_the_final_pass(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        recorded: list[int] = []

        def spy(prompt_tokens: int, max_input_tokens: int, max_completion_tokens: int) -> None:
            recorded.append(prompt_tokens)
            real_ensure_budget(prompt_tokens, max_input_tokens, max_completion_tokens)

        monkeypatch.setattr(summarizer_module, "ensure_budget", spy)
        config = make_config(language="ru")
        usable = usable_of(config)
        engine = make_engine(config)
        source = ". ".join(f"Предложение номер {i} содержит факты." for i in range(900))
        expected_chunks = ChunkPlanner(
            COUNTER.count, usable, config.overlap_ratio, language="ru"
        ).split(source)
        result = await engine.summarize(source)
        assert COUNTER.count(source) > usable  # the hierarchical path ran
        assert result.text == "ИТОГ"
        assert result.tree is None  # C4 fills the tree
        assert all(
            tokens + config.max_completion_tokens <= config.max_input_tokens for tokens in recorded
        )
        assert len(recorded) == len(expected_chunks) + 1  # chunks + final fold
        assert result.usage.per_level[0].requests == len(expected_chunks)
        assert result.usage.per_level[-1].requests == 1


class TestTruncation:
    def test_truncate_to_tokens_is_an_exact_prefix(self) -> None:
        source = text_with_tokens(250)
        truncated = truncate_to_tokens(source, 100, COUNTER.count)
        assert COUNTER.count(truncated) == 100
        assert source.startswith(truncated)
        assert truncated.endswith("слово ") or truncated.endswith("слово")

    def test_truncate_leaves_small_texts_untouched(self) -> None:
        source = text_with_tokens(80)
        assert truncate_to_tokens(source, 100, COUNTER.count) == source

    async def test_single_step_keeps_empty_per_level(self, tmp_path: Path) -> None:
        config = make_config()
        engine = make_engine(config)
        result = await engine.summarize("Короткий текст.")
        assert result.usage.per_level == ()

    async def test_exact_usable_boundary_uses_the_single_step(self) -> None:
        config = make_config()
        usable = usable_of(config)
        engine = make_engine(config)
        source = text_with_exact_tokens(usable)
        result = await engine.summarize(source)
        assert result.usage.per_level == ()
        assert result.usage.requests == 1

    async def test_stagnation_fires_at_the_exact_threshold(self) -> None:
        # The equality boundary of `compression >= min_compression_ratio`:
        # a mutant `>` would continue the loop instead of forcing the fold.
        usable = usable_of(make_config())
        source = text_with_tokens(3 * usable)
        n = COUNTER.count(source)
        summary_text = text_with_tokens(round(n * 0.5))
        merged_expected = COUNTER.count(f"[1] {summary_text}")
        config = make_config(min_compression_ratio=merged_expected / n)
        engine = make_engine(config)
        calls = patch_level(engine, [summary_text])
        result = await engine.summarize(source)
        assert calls == [0]  # the equality still forces the final fold
        assert any("stagnation" in warning for warning in result.warnings)
