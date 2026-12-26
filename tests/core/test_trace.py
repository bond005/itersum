"""C4 tests: the summary tree and one-shot chunk recovery."""

import json
from typing import cast

import httpx2 as httpx
import openai
import pytest
from tests.helpers import FakeSleep, chat_body, error_body, make_client_cfg, make_transport

from itersum.config import SummarizerConfig
from itersum.core.chunker import Chunk, ChunkPlanner
from itersum.core.summarizer import IterativeSummarizer
from itersum.infra.client import CachedAsyncOpenAI
from itersum.infra.tokens import TokenCounter

COUNTER = TokenCounter(model_name="gpt-4o-mini")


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


def source_over_usable() -> str:
    make_config().payload_usable(COUNTER)
    return ". ".join(f"Предложение номер {i} содержит факты." for i in range(900))


def user_content(request: httpx.Request) -> str:
    body = json.loads(request.content)
    messages = cast(list[dict[str, object]], body["messages"])
    return cast(str, messages[1]["content"])


class TestRecovery:
    async def test_failed_chunk_is_retried_once_at_0_2(self) -> None:
        temperatures: dict[str, list[float]] = {}
        requests: dict[str, int] = {}

        async def handler(request: httpx.Request) -> httpx.Response:
            content = user_content(request)
            key = content.split("\n")[-1]
            temperatures.setdefault(key, []).append(
                cast(float, json.loads(request.content)["temperature"])
            )
            requests[key] = requests.get(key, 0) + 1
            if "Второй." in content and requests[key] <= 3:
                # client retries twice (500, 500), the engine retries once (200)
                return httpx.Response(500, json=error_body("boom", "server_error"))
            return httpx.Response(200, json=chat_body())

        config = make_config()
        client = CachedAsyncOpenAI(
            make_client_cfg(retry_times_sec=(0.1, 0.1)),
            sleep=FakeSleep(),
            http_client=make_transport(handler),
        )
        engine = IterativeSummarizer(config, client=client)
        chunks = [
            Chunk(index=0, text="Первый.", start=0, end=7, position="beginning"),
            Chunk(index=1, text="Второй.", start=7, end=14, position="middle"),
            Chunk(index=2, text="Третий.", start=14, end=21, position="end"),
        ]
        result = await engine.process_level(chunks, level=0)
        second = [temps for key, temps in temperatures.items() if "Второй" in key][0]
        assert second == [0.3, 0.3, 0.3, 0.2]  # 2 client retries at 0.3, recovery at 0.2
        assert result.summaries[1].retried is True
        assert result.summaries[0].retried is False
        assert result.usage.requests == 3  # only successful completions count

    async def test_repeated_failure_surfaces(self) -> None:
        requests: dict[str, int] = {}

        async def handler(request: httpx.Request) -> httpx.Response:
            content = user_content(request)
            key = content.split("\n")[-1]
            requests[key] = requests.get(key, 0) + 1
            return httpx.Response(500, json=error_body("boom", "server_error"))

        config = make_config()
        client = CachedAsyncOpenAI(
            make_client_cfg(retry_times_sec=(0.1, 0.1)),
            sleep=FakeSleep(),
            http_client=make_transport(handler),
        )
        engine = IterativeSummarizer(config, client=client)
        chunks = ChunkPlanner(
            COUNTER.count, config.payload_usable(COUNTER), 0.0, language="ru"
        ).split("Первый. Второй.")
        with pytest.raises(openai.APIStatusError):
            await engine.process_level(chunks, level=0)
        second = [value for key, value in requests.items() if "Второй" in key][0]
        assert second == 6  # (1 + 2 client retries) x (initial + one recovery)


class TestTree:
    async def test_hierarchical_tree_recovers_links_and_usage(self) -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=chat_body("кратко."))

        config = make_config(trace=True)
        client = CachedAsyncOpenAI(config.client, http_client=make_transport(handler))
        engine = IterativeSummarizer(config, client=client)
        source = source_over_usable()
        result = await engine.summarize(source)
        assert result.tree is not None
        assert len(result.tree.levels) == 1  # one map level + final fold
        level = result.tree.levels[0]
        for chunk in level.chunks:
            assert chunk.text == source[chunk.start : chunk.end]  # source links
        assert [s.chunk_index for s in level.summaries] == [c.index for c in level.chunks]
        assert result.tree.final.text == result.text
        total = level.usage
        total_requests = total.requests + result.tree.final.usage.requests
        total_input = total.input_tokens + result.tree.final.usage.input_tokens
        total_output = total.output_tokens + result.tree.final.usage.output_tokens
        assert (total_requests, total_input, total_output) == (
            result.usage.requests,
            result.usage.input_tokens,
            result.usage.output_tokens,
        )

    async def test_single_step_trace_has_empty_levels(self) -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=chat_body("итог"))

        config = make_config(trace=True)
        client = CachedAsyncOpenAI(config.client, http_client=make_transport(handler))
        engine = IterativeSummarizer(config, client=client)
        result = await engine.summarize("Короткий текст.")
        assert result.tree is not None
        assert result.tree.levels == ()
        assert result.tree.final.text == "итог"

    async def test_retried_flag_is_visible_in_the_tree(self) -> None:
        requests: dict[str, int] = {}

        async def handler(request: httpx.Request) -> httpx.Response:
            content = user_content(request)
            key = content.split("\n")[-1]
            requests[key] = requests.get(key, 0) + 1
            if "Второй." in content and requests[key] <= 3:
                return httpx.Response(500, json=error_body("boom", "server_error"))
            return httpx.Response(200, json=chat_body("кратко."))

        config = make_config(trace=True)
        client = CachedAsyncOpenAI(
            make_client_cfg(retry_times_sec=(0.1, 0.1)),
            sleep=FakeSleep(),
            http_client=make_transport(handler),
        )
        engine = IterativeSummarizer(config, client=client)
        chunks = [
            Chunk(index=0, text="Первый.", start=0, end=7, position="beginning"),
            Chunk(index=1, text="Второй.", start=7, end=14, position="middle"),
            Chunk(index=2, text="Третий.", start=14, end=21, position="end"),
        ]
        result = await engine.process_level(chunks, level=0)
        assert result.summaries[1].retried is True

    async def test_level1_links_refer_to_the_merged_text(self) -> None:
        # Build a two-map-level run via the scripted fake and check that
        # level-1 chunk offsets resolve inside the level-0 merged text.
        source = source_over_usable()
        n = COUNTER.count(source)
        engine_cfg = make_config(trace=True, language="ru")
        usable = engine_cfg.payload_usable(COUNTER)
        chunk_count = len(
            ChunkPlanner(COUNTER.count, usable, engine_cfg.overlap_ratio, language="ru").split(
                source
            )
        )
        # per-chunk summary: merged(0) = chunk_count * per_chunk stays above
        # usable (second map level) but compresses below the stagnation bound.
        per_chunk = round(0.9 * n / chunk_count)
        assert per_chunk <= usable
        big = text_with_tokens(per_chunk)
        client = CachedAsyncOpenAI(
            engine_cfg.client,
            http_client=make_transport(
                lambda request: httpx.Response(200, json=chat_body("мало."))
            ),
        )
        engine = IterativeSummarizer(engine_cfg, client=client)

        async def fake_process_level(chunks: object, level: int, question: object = None) -> object:
            from itersum.core.summarizer import LevelResult, LevelSummary
            from itersum.result import LevelUsage

            chunk_list = cast(list[object], chunks)
            texts = ["мало." for _ in chunk_list] if level == 1 else [big for _ in chunk_list]
            return LevelResult(
                level=level,
                summaries=tuple(
                    LevelSummary(chunk_index=index, text=text) for index, text in enumerate(texts)
                ),
                usage=LevelUsage(level=level, requests=len(texts)),
            )

        engine.process_level = fake_process_level  # type: ignore[assignment, method-assign]
        result = await engine.summarize(source)
        assert result.tree is not None
        assert len(result.tree.levels) == 2
        level0 = result.tree.levels[0]

        merged_text = ""
        for summary_trace in level0.summaries:
            merged_text = (merged_text + "\n\n" if merged_text else "") + (
                f"[{summary_trace.chunk_index + 1}] {summary_trace.text}"
            )
        for chunk in result.tree.levels[1].chunks:
            assert chunk.text == merged_text[chunk.start : chunk.end]
