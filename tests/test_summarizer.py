"""B5 tests: the single-pass engine, API parity and the offline example."""

import asyncio
import json
import subprocess
import sys
from pathlib import Path
from typing import cast

import httpx2 as httpx
import pytest

import itersum.api as api_module
from itersum.config import SummarizerConfig
from itersum.core.summarizer import IterativeSummarizer
from itersum.infra.client import CachedAsyncOpenAI
from itersum.infra.storage import DiskResponseCache
from tests.helpers import chat_body, make_client_cfg, make_transport

ROOT = Path(__file__).resolve().parents[1]


def make_engine_config(**overrides: object) -> SummarizerConfig:
    values: dict[str, object] = {
        "max_input_tokens": 2048,
        "client": make_client_cfg(),
        "language": "en",
        "n_candidates": 1,
        "n_candidates_final": 1,
    }
    values.update(overrides)
    return SummarizerConfig(**values)  # type: ignore[arg-type]


def make_engine(
    client: CachedAsyncOpenAI | None, **config_overrides: object
) -> IterativeSummarizer:
    return IterativeSummarizer(make_engine_config(**config_overrides), client=client)


class TestClientReuse:
    def test_get_client_returns_the_same_instance(self) -> None:
        # Регрессия B3/E5: _get_client создавал новый CachedAsyncOpenAI (с новым
        # RateLimiter) на каждый вызов — уровни иерархии и параллельные
        # документы не делили лимиты клиента.
        engine = IterativeSummarizer(make_engine_config(), client=None)
        first = engine._get_client()  # noqa: SLF001
        second = engine._get_client()  # noqa: SLF001
        assert first is second
        assert isinstance(first, CachedAsyncOpenAI)


class TestSinglePass:
    async def test_returns_fixed_text_with_usage(self) -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=chat_body("fixed"))

        client = CachedAsyncOpenAI(make_client_cfg(), http_client=make_transport(handler))
        engine = make_engine(client)
        result = await engine.summarize("short text")
        assert result.text == "fixed"
        assert result.tree is None
        assert result.candidate_scores == {}
        assert result.warnings == []
        assert result.usage.requests == 1
        assert (result.usage.input_tokens, result.usage.output_tokens) == (10, 20)

    async def test_prompt_contains_system_and_payload(self) -> None:
        captured: list[dict[str, object]] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            captured.append(json.loads(request.content))
            return httpx.Response(200, json=chat_body())

        client = CachedAsyncOpenAI(make_client_cfg(), http_client=make_transport(handler))
        await make_engine(client).summarize("short text")
        messages = cast(list[dict[str, object]], captured[0]["messages"])
        assert messages[0]["role"] == "system"
        user_content = messages[1]["content"]
        assert isinstance(user_content, str)
        assert "short text" in user_content
        # B2-D3: инструкция — в system, входной текст — в user
        system_content = messages[0]["content"]
        assert "Synthesize the given parts" in system_content  # финальная инструкция прохода
        assert "words" not in user_content and "words" not in system_content

    async def test_ru_text_with_auto_language(self) -> None:
        captured: list[dict[str, object]] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            captured.append(json.loads(request.content))
            return httpx.Response(200, json=chat_body("итог"))

        client = CachedAsyncOpenAI(make_client_cfg(), http_client=make_transport(handler))
        engine = make_engine(client, language="auto")
        result = await engine.summarize("Русский текст для проверки.")
        assert result.text == "итог"
        messages = cast(list[dict[str, object]], captured[0]["messages"])
        system_content = cast(str, messages[0]["content"])
        assert "редактор" in system_content  # RU-системный промпт
        assert "Объедините" in system_content  # финальная инструкция прохода

    async def test_question_reaches_the_system_prompt(self) -> None:
        # B2-D3: пользовательское дополнение из конфига попадает в системный
        # промпт, отделённое двумя переводами строки; технический кап на него
        # не влияет (даже малый кап его не трогает).
        captured: list[dict[str, object]] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            captured.append(json.loads(request.content))
            return httpx.Response(200, json=chat_body())

        config = make_engine_config(question="Focus on dates.", max_completion_tokens=64)
        client = CachedAsyncOpenAI(config.client, http_client=make_transport(handler))
        await IterativeSummarizer(config, client=client).summarize("short text")
        messages = cast(list[dict[str, object]], captured[0]["messages"])
        content = cast(str, messages[0]["content"])
        assert "\n\nFocus on dates." in content
        assert "Criteria" not in content

    async def test_compression_equality_boundary_breaks_silently(self) -> None:
        # Мутант `<` вместо `<=` в `if merged_tokens <= usable` меняет поведение
        # ровно на равенстве: под мутантом появляется предупреждение о застое
        # сжатия и лишние фолды. Число чанков k определяем сухим прогоном
        # (планировщик зависит только от входа), затем бинарным поиском
        # подгоняем ответ A так, чтобы count("[1] A\n\n…[k] A") == usable.
        from itersum.infra.tokens import TokenCounter

        counter = TokenCounter(model_name="gpt-4o-mini")
        config = make_engine_config()
        usable = config.payload_usable(counter)
        input_text = "слово. " * 900  # > usable: несколько чанков

        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=chat_body("x"))

        client = CachedAsyncOpenAI(config.client, http_client=make_transport(handler))
        engine = IterativeSummarizer(config, client=client)
        dry = await engine.summarize(input_text)
        k = dry.usage.requests - 1  # минус финальный запрос

        def merged_count(a_words: int) -> int:
            a = "слово " * a_words
            merged = "\n\n".join(f"[{i + 1}] {a}" for i in range(k))
            return counter.count(merged)

        low, high = 1, 2000
        while low < high:
            mid = (low + high) // 2
            if merged_count(mid) >= usable:
                high = mid
            else:
                low = mid + 1
        summary = "слово " * low
        merged = "\n\n".join(f"[{i + 1}] {summary}" for i in range(k))
        assert counter.count(merged) == usable

        async def full_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=chat_body(summary))

        client = CachedAsyncOpenAI(config.client, http_client=make_transport(full_handler))
        engine = IterativeSummarizer(config, client=client)
        result = await engine.summarize(input_text)
        assert result.warnings == []
        assert result.usage.requests == k + 1  # один уровень + финал, без лишних фолдов

    async def test_final_candidate_scores_are_reported(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Мутант `if result.scores:` -> всегда ложь прячет скоры финального
        # кандидата; тест с фейковым селектором возвращает их и проверяет путь.
        from itersum.core.selector import CandidateResult

        class FakeSelector:
            def __init__(self, *args: object, **kwargs: object) -> None:
                pass

            async def select(self, messages: object, temperatures: object) -> CandidateResult:
                return CandidateResult(
                    text="fixed",
                    retried=False,
                    completions=(),
                    rejected=(),
                    accepted=1,
                    scores=((0.0, 0.9, 0.8, 0.85),),
                )

        monkeypatch.setattr(
            "itersum.core.summarizer.CandidateSelector", FakeSelector
        )
        config = make_engine_config()
        client = CachedAsyncOpenAI(config.client, http_client=make_transport(
            lambda request: httpx.Response(200, json=chat_body())
        ))
        engine = IterativeSummarizer(config, client=client)
        result = await engine.summarize("short text")
        assert result.candidate_scores == {0: {0: [(0.0, 0.9, 0.8, 0.85)]}}

    async def test_tokenizer_fallback_warning_is_collected(self, tmp_path: Path) -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=chat_body())

        config = make_engine_config(
            client=make_client_cfg(model="mystery-llm", cache_dir=str(tmp_path))
        )
        client = CachedAsyncOpenAI(config.client, http_client=make_transport(handler))
        result = await IterativeSummarizer(config, client=client).summarize("short text")
        assert any("unknown model" in warning for warning in result.warnings)

    async def test_cache_replay_reports_identical_usage(self, tmp_path: Path) -> None:
        attempts = 0

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            return httpx.Response(200, json=chat_body())

        config = make_engine_config(client=make_client_cfg(cache_dir=str(tmp_path)))
        cache = DiskResponseCache(tmp_path)
        first = await IterativeSummarizer(
            config,
            client=CachedAsyncOpenAI(
                config.client, cache=cache, http_client=make_transport(handler)
            ),
        ).summarize("short text")
        second = await IterativeSummarizer(
            config,
            client=CachedAsyncOpenAI(
                config.client, cache=cache, http_client=make_transport(handler)
            ),
        ).summarize("short text")
        assert attempts == 1
        assert (first.usage.requests, first.usage.cache_hits) == (1, 0)
        assert (second.usage.requests, second.usage.cache_hits) == (0, 1)
        assert first.usage.input_tokens == second.usage.input_tokens
        assert first.usage.output_tokens == second.usage.output_tokens
        assert first.text == second.text

    async def test_engine_builds_its_own_client_with_cache(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=chat_body("fixed"))

        client = CachedAsyncOpenAI(make_client_cfg(), http_client=make_transport(handler))
        seen: dict[str, object] = {}

        def fake_factory(cfg: object, cache: object = None) -> CachedAsyncOpenAI:
            seen["cache"] = cache
            return client

        monkeypatch.setattr("itersum.core.summarizer.CachedAsyncOpenAI", fake_factory)
        config = make_engine_config(client=make_client_cfg(cache_dir=str(tmp_path)))
        # No explicit client: the engine default (None) is what builds its own.
        result = await IterativeSummarizer(config).summarize("short text")
        assert result.text == "fixed"
        assert isinstance(seen["cache"], DiskResponseCache)

    def test_get_client_reuses_the_cache_instance(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: list[object] = []
        client = CachedAsyncOpenAI(make_client_cfg())

        def fake_factory(cfg: object, cache: object = None) -> CachedAsyncOpenAI:
            seen.append(cache)
            return client

        monkeypatch.setattr("itersum.core.summarizer.CachedAsyncOpenAI", fake_factory)
        config = make_engine_config(client=make_client_cfg(cache_dir=str(tmp_path)))
        engine = IterativeSummarizer(config)
        engine._get_client()
        engine._get_client()
        # Один клиент на движок: фабрика вызывается один раз, кэш — общий
        assert len(seen) == 1
        assert seen[0] is not None  # построенный кэш передаётся клиенту


class TestApiParity:
    def test_summarize_and_summarize_async_share_the_engine(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=chat_body("fixed"))

        config = make_engine_config()
        client = CachedAsyncOpenAI(config.client, http_client=make_transport(handler))

        def fake_engine(config: SummarizerConfig) -> IterativeSummarizer:
            return IterativeSummarizer(config, client=client)

        monkeypatch.setattr(api_module, "_engine", fake_engine)
        sync_result = api_module.summarize("short text", config)
        async_result = asyncio.run(api_module.summarize_async("short text", config))
        assert sync_result.text == async_result.text == "fixed"
        assert sync_result.usage == async_result.usage

    def test_full_run_loads_no_scoring_extras(self) -> None:
        code = (
            "import sys\n"
            "import httpx2 as httpx\n"
            "import itersum.api as api_module\n"
            "from itersum.config import SummarizerConfig\n"
            "from itersum.core.summarizer import IterativeSummarizer\n"
            "from itersum.infra.client import CachedAsyncOpenAI\n"
            "from tests.helpers import chat_body, make_client_cfg, make_transport\n"
            "async def handler(request):\n"
            "    return httpx.Response(200, json=chat_body('fixed'))\n"
            "config = SummarizerConfig(max_input_tokens=2048, client=make_client_cfg(),"
            " language='en', n_candidates=1, n_candidates_final=1)\n"
            "client = CachedAsyncOpenAI(config.client, http_client=make_transport(handler))\n"
            "api_module._engine = lambda config: IterativeSummarizer(config, client=client)\n"
            "result = api_module.summarize('short text', config)\n"
            "assert result.text == 'fixed'\n"
            "assert 'torch' not in sys.modules\n"
            "assert 'transformers' not in sys.modules\n"
        )
        subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT)
