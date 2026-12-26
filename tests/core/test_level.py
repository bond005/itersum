"""C2 tests: one hierarchy level — order, positions, I1 with markers, merge."""

import asyncio
import json
from pathlib import Path
from typing import cast

import httpx2 as httpx
import pytest
from tests.helpers import chat_body, make_client_cfg, make_transport

import itersum.core.summarizer as summarizer_module
from itersum.config import SummarizerConfig
from itersum.core.chunker import Chunk
from itersum.core.summarizer import IterativeSummarizer, LevelResult, LevelSummary, merge_level
from itersum.exceptions import BudgetViolationError
from itersum.infra.client import CachedAsyncOpenAI
from itersum.infra.storage import DiskResponseCache
from itersum.infra.tokens import ensure_budget as real_ensure_budget
from itersum.result import LevelUsage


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


def chunks(texts: list[str]) -> list[Chunk]:
    offset = 0
    result = []
    for index, text in enumerate(texts):
        result.append(
            Chunk(
                index=index,
                text=text,
                start=offset,
                end=offset + len(text),
                position=(
                    "beginning" if index == 0 else "end" if index == len(texts) - 1 else "middle"
                ),
            )
        )
        offset += len(text)
    return result


class TestLevelOrder:
    async def test_reversed_completion_order_keeps_source_order(self) -> None:
        calls: list[str] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            user = cast(str, body["messages"][1]["content"])
            # the last chunk answers instantly, the first one is slowest
            if "ЧАСТЬ-1" in user:
                await asyncio.sleep(0.03)
                calls.append("chunk-1")
            elif "ЧАСТЬ-2" in user:
                await asyncio.sleep(0.02)
                calls.append("chunk-2")
            else:
                calls.append("chunk-3")
            return httpx.Response(200, json=chat_body(user.split("\n")[-1]))

        config = make_config()
        client = CachedAsyncOpenAI(config.client, http_client=make_transport(handler))
        engine = IterativeSummarizer(config, client=client)
        result = await engine.process_level(chunks(["ЧАСТЬ-1.", "ЧАСТЬ-2.", "ЧАСТЬ-3."]), level=0)
        assert calls == ["chunk-3", "chunk-2", "chunk-1"]  # completion order reversed
        assert [summary.chunk_index for summary in result.summaries] == [0, 1, 2]
        merged = merge_level(result)
        assert merged.index("[1]") < merged.index("[2]") < merged.index("[3]")
        assert "ЧАСТЬ-1" in merged.split("\n")[0]  # marker line carries the first summary

    async def test_leaf_prompts_carry_positions(self) -> None:
        captured: list[dict[str, object]] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            captured.append(json.loads(request.content))
            return httpx.Response(200, json=chat_body())

        config = make_config()
        client = CachedAsyncOpenAI(config.client, http_client=make_transport(handler))
        engine = IterativeSummarizer(config, client=client)
        await engine.process_level(chunks(["Первый.", "Второй.", "Третий."]), level=0)
        contents = []
        for body in captured:
            messages = cast(list[dict[str, object]], body["messages"])
            contents.append(cast(str, messages[1]["content"]))
        # порядок прихода ответов конкурентен — проверяем пары без индекса
        pairs = [
            ("Part 1 of 3", "beginning"),
            ("Part 2 of 3", "middle"),
            ("Part 3 of 3", "end"),
        ]
        assert all(any(p in c and pos in c for c in contents) for p, pos in pairs)

    async def test_ru_positions_are_localized(self) -> None:
        captured: list[dict[str, object]] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            captured.append(json.loads(request.content))
            return httpx.Response(200, json=chat_body())

        config = make_config(language="auto")
        client = CachedAsyncOpenAI(config.client, http_client=make_transport(handler))
        engine = IterativeSummarizer(config, client=client)
        await engine.process_level(chunks(["Первый факт.", "Второй факт."]), level=0)
        contents = []
        for body in captured:
            messages = cast(list[dict[str, object]], body["messages"])
            contents.append(cast(str, messages[1]["content"]))
        pairs = [("Часть 1 из 2", "начало"), ("Часть 2 из 2", "конец")]
        assert all(any(p in c and pos in c for c in contents) for p, pos in pairs)


class TestBudgetWithMarkers:
    async def test_i1_checked_for_every_rendered_prompt(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        recorded: list[int] = []

        def spy(prompt_tokens: int, max_input_tokens: int, max_completion_tokens: int) -> None:
            recorded.append(prompt_tokens)
            real_ensure_budget(prompt_tokens, max_input_tokens, max_completion_tokens)

        monkeypatch.setattr(summarizer_module, "ensure_budget", spy)

        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=chat_body())

        config = make_config()
        client = CachedAsyncOpenAI(config.client, http_client=make_transport(handler))
        engine = IterativeSummarizer(config, client=client)
        await engine.process_level(chunks(["Первый.", "Второй.", "Третий."]), level=0)
        assert len(recorded) == 3  # one check per chunk, markers included
        assert all(
            tokens + config.max_completion_tokens <= config.max_input_tokens for tokens in recorded
        )

    async def test_budget_violation_blocks_all_sends(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def raising(prompt_tokens: int, max_input_tokens: int, max_completion_tokens: int) -> None:
            raise BudgetViolationError("boom")

        monkeypatch.setattr(summarizer_module, "ensure_budget", raising)
        sends = 0

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal sends
            sends += 1
            return httpx.Response(200, json=chat_body())

        config = make_config()
        client = CachedAsyncOpenAI(config.client, http_client=make_transport(handler))
        engine = IterativeSummarizer(config, client=client)
        with pytest.raises(BudgetViolationError, match="boom"):
            await engine.process_level(chunks(["Первый.", "Второй.", "Третий."]), level=0)
        assert sends == 0


class TestMergeAndUsage:
    def test_marker_format_is_exact(self) -> None:
        result = LevelResult(
            level=1,
            summaries=(
                LevelSummary(chunk_index=0, text="a"),
                LevelSummary(chunk_index=1, text="b"),
            ),
            usage=LevelUsage(level=1, requests=2),
        )
        assert merge_level(result) == "[1] a\n\n[2] b"

    def test_level_types_are_immutable(self) -> None:
        summary = LevelSummary(chunk_index=0, text="a")
        with pytest.raises(AttributeError):
            summary.text = "changed"  # type: ignore[misc]
        result = LevelResult(
            level=0,
            summaries=(summary,),
            usage=LevelUsage(level=0),
        )
        with pytest.raises(AttributeError):
            result.level = 1  # type: ignore[misc]

    async def test_level_usage_accumulates(self, tmp_path: Path) -> None:
        sends = 0

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal sends
            sends += 1
            return httpx.Response(200, json=chat_body())

        config = make_config(client=make_client_cfg(cache_dir=str(tmp_path)))
        cache = DiskResponseCache(tmp_path)
        client = CachedAsyncOpenAI(config.client, cache=cache, http_client=make_transport(handler))
        engine = IterativeSummarizer(config, client=client)
        first = await engine.process_level(chunks(["Первый.", "Второй.", "Третий."]), level=0)
        assert first.usage.level == 0
        assert first.usage.requests == 3
        assert (first.usage.input_tokens, first.usage.output_tokens) == (30, 60)
        second = await engine.process_level(chunks(["Первый.", "Второй.", "Третий."]), level=0)
        assert second.usage.requests == 0  # replay: cached
        assert (second.usage.input_tokens, second.usage.output_tokens) == (30, 60)

    async def test_leaf_question_from_the_config_reaches_the_system_prompt(self) -> None:
        # B2-D3: пользовательское дополнение из конфига попадает в системный
        # промпт после инструкции, отделённое двумя переводами строки, без
        # каких-либо префиксов.
        captured: list[dict[str, object]] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            captured.append(json.loads(request.content))
            return httpx.Response(200, json=chat_body())

        config = make_config(
            language="auto", question="Сосредоточьтесь на датах.", max_completion_tokens=64
        )
        client = CachedAsyncOpenAI(config.client, http_client=make_transport(handler))
        engine = IterativeSummarizer(config, client=client)
        await engine.process_level(chunks(["Длинный текст для листового промпта."]), level=0)
        messages = cast(list[dict[str, object]], captured[0]["messages"])
        system = cast(str, messages[0]["content"])
        assert "\n\nСосредоточьтесь на датах." in system
        assert "Критерии" not in system

    async def test_empty_chunk_list_yields_empty_level(self) -> None:
        config = make_config()
        engine = IterativeSummarizer(config, client=None)
        result = await engine.process_level([], level=2)
        assert result.level == 2
        assert result.summaries == ()
        assert result.usage == LevelUsage(level=2)
