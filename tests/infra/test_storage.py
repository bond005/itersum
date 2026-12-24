"""B4 tests: disk cache keys, round-trip, offline replay, secrets, failures."""

import asyncio
from pathlib import Path

import httpx2 as httpx
import pytest

from itersum.infra.client import CachedAsyncOpenAI, CacheRequest, Completion
from itersum.infra.storage import DiskResponseCache, build_cache, make_cache_key
from tests.helpers import chat_body, make_client_cfg, make_transport, messages


def make_request(temperature: float = 0.3) -> CacheRequest:
    return CacheRequest(
        model="gpt-4o-mini",
        messages=(("user", "hi"),),
        temperature=temperature,
        max_tokens=512,
    )


class TestCacheKey:
    def test_key_is_deterministic(self) -> None:
        assert make_cache_key(make_request()) == make_cache_key(make_request())

    def test_temperature_changes_the_key(self) -> None:
        assert make_cache_key(make_request(0.3)) != make_cache_key(make_request(0.7))

    def test_messages_change_the_key(self) -> None:
        other = CacheRequest(
            model="gpt-4o-mini",
            messages=(("user", "bye"),),
            temperature=0.3,
            max_tokens=512,
        )
        assert make_cache_key(make_request()) != make_cache_key(other)

    def test_key_is_a_sha256_hex(self) -> None:
        assert len(make_cache_key(make_request())) == 64


class TestDiskCache:
    def test_round_trip(self, tmp_path: Path) -> None:
        cache = DiskResponseCache(tmp_path)
        asyncio.run(
            cache.put(
                make_request(), Completion(text="summary", prompt_tokens=10, completion_tokens=20)
            )
        )
        cached = asyncio.run(cache.get(make_request()))
        assert cached is not None
        assert cached.text == "summary"
        assert (cached.prompt_tokens, cached.completion_tokens) == (10, 20)
        assert cached.from_cache is True

    def test_miss_returns_none_without_warning(self, tmp_path: Path) -> None:
        cache = DiskResponseCache(tmp_path)
        assert asyncio.run(cache.get(make_request())) is None
        assert cache.warnings == []

    def test_corrupt_entry_is_a_miss_with_warning(self, tmp_path: Path) -> None:
        cache = DiskResponseCache(tmp_path)
        (tmp_path / f"{make_cache_key(make_request())}.json").write_text(
            "{invalid", encoding="utf-8"
        )
        assert asyncio.run(cache.get(make_request())) is None
        assert len(cache.warnings) == 1

    def test_corrupt_entry_is_overwritten_by_put(self, tmp_path: Path) -> None:
        cache = DiskResponseCache(tmp_path)
        (tmp_path / f"{make_cache_key(make_request())}.json").write_text(
            "{invalid", encoding="utf-8"
        )
        asyncio.run(
            cache.put(make_request(), Completion(text="ok", prompt_tokens=1, completion_tokens=2))
        )
        cached = asyncio.run(cache.get(make_request()))
        assert cached is not None
        assert cached.text == "ok"

    def test_put_leaves_no_temp_files(self, tmp_path: Path) -> None:
        cache = DiskResponseCache(tmp_path)
        asyncio.run(
            cache.put(make_request(), Completion(text="ok", prompt_tokens=1, completion_tokens=2))
        )
        names = sorted(path.name for path in tmp_path.iterdir())
        assert names == [f"{make_cache_key(make_request())}.json"]

    def test_write_failure_is_a_warning_not_an_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def raising_replace(source: object, destination: object) -> None:
            raise OSError("disk full")

        monkeypatch.setattr("itersum.infra.storage.os.replace", raising_replace)
        cache = DiskResponseCache(tmp_path)
        asyncio.run(
            cache.put(make_request(), Completion(text="ok", prompt_tokens=1, completion_tokens=2))
        )
        assert len(cache.warnings) == 1
        assert asyncio.run(cache.get(make_request())) is None

    def test_read_failure_is_a_miss_with_warning(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / f"{make_cache_key(make_request())}.json").write_text(
            '{"text": "ok", "prompt_tokens": 1, "completion_tokens": 2}', encoding="utf-8"
        )
        monkeypatch.setattr("itersum.infra.storage._read_entry", raising_read)
        cache = DiskResponseCache(tmp_path)
        assert asyncio.run(cache.get(make_request())) is None
        assert len(cache.warnings) == 1

    @pytest.mark.parametrize(
        "payload",
        [
            '{"prompt_tokens": 1, "completion_tokens": 2}',
            '{"text": 1, "prompt_tokens": 1, "completion_tokens": 2}',
            '{"text": "ok", "prompt_tokens": "x", "completion_tokens": 2}',
            '{"text": "ok", "prompt_tokens": -1, "completion_tokens": 2}',
            '{"text": "ok", "prompt_tokens": 1, "completion_tokens": true}',
            "[1, 2, 3]",
        ],
    )
    def test_schema_violations_are_misses(self, tmp_path: Path, payload: str) -> None:
        cache = DiskResponseCache(tmp_path)
        (tmp_path / f"{make_cache_key(make_request())}.json").write_text(payload, encoding="utf-8")
        assert asyncio.run(cache.get(make_request())) is None
        assert len(cache.warnings) == 1

    def test_mkdir_failure_is_a_warning(self, tmp_path: Path) -> None:
        blocker = tmp_path / "blocker"
        blocker.write_text("file", encoding="utf-8")
        cache = DiskResponseCache(blocker / "sub")
        asyncio.run(
            cache.put(make_request(), Completion(text="ok", prompt_tokens=1, completion_tokens=2))
        )
        assert len(cache.warnings) == 1


def raising_read(path: object) -> None:
    raise OSError("unreadable")


class TestBuildCache:
    def test_none_disables_cache(self) -> None:
        assert build_cache(None) is None

    def test_path_creates_cache(self, tmp_path: Path) -> None:
        assert isinstance(build_cache(str(tmp_path)), DiskResponseCache)


class TestClientReplay:
    async def test_replay_needs_no_network(self, tmp_path: Path) -> None:
        attempts = 0

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            return httpx.Response(200, json=chat_body())

        cache = DiskResponseCache(tmp_path)
        client = CachedAsyncOpenAI(
            make_client_cfg(), cache=cache, http_client=make_transport(handler)
        )
        first = await client.complete(messages(), temperature=0.3, max_completion_tokens=512)
        assert first.from_cache is False

        def broken(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("offline")

        offline = CachedAsyncOpenAI(
            make_client_cfg(), cache=cache, http_client=make_transport(broken)
        )
        second = await offline.complete(messages(), temperature=0.3, max_completion_tokens=512)
        assert second.from_cache is True
        assert second.text == first.text == "ok"
        assert attempts == 1

    async def test_temperature_change_hits_the_network(self, tmp_path: Path) -> None:
        attempts = 0

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            return httpx.Response(200, json=chat_body())

        cache = DiskResponseCache(tmp_path)
        client = CachedAsyncOpenAI(
            make_client_cfg(), cache=cache, http_client=make_transport(handler)
        )
        first = await client.complete(messages(), temperature=0.3, max_completion_tokens=512)
        second = await client.complete(messages(), temperature=0.7, max_completion_tokens=512)
        assert attempts == 2
        assert first.from_cache is False
        assert second.from_cache is False

    async def test_no_api_key_in_cache_files(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=chat_body())

        cache = DiskResponseCache(tmp_path)
        client = CachedAsyncOpenAI(
            make_client_cfg(api_key="secret-key-123"),
            cache=cache,
            http_client=make_transport(handler),
        )
        await client.complete(messages(), temperature=0.3, max_completion_tokens=512)
        for path in tmp_path.iterdir():
            assert "secret-key-123" not in path.name
            assert "secret-key-123" not in path.read_text(encoding="utf-8")
        assert "secret-key-123" not in caplog.text
