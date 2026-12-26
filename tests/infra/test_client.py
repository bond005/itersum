"""B3 tests: CachedAsyncOpenAI retries, rate limits, and cache protocol."""

import asyncio
import json
from dataclasses import replace

import httpx2 as httpx
import openai
import pytest

from itersum.config import ClientConfig
from itersum.exceptions import InvalidConfigError
from itersum.infra.client import (
    CachedAsyncOpenAI,
    CacheRequest,
    Completion,
    RateLimiter,
    _is_retryable,
)
from tests.helpers import (
    FakeSleep,
    chat_body,
    error_body,
    make_client_cfg,
    make_transport,
    messages,
)


class TestConstruction:
    def test_missing_api_key_raises(self) -> None:
        with pytest.raises(InvalidConfigError, match="OPENAI_API_KEY"):
            CachedAsyncOpenAI(ClientConfig(model="gpt-4o-mini", base_url="http://x/v1"))

    def test_missing_base_url_raises(self) -> None:
        with pytest.raises(InvalidConfigError, match="OPENAI_BASE_URL"):
            CachedAsyncOpenAI(ClientConfig(model="gpt-4o-mini", api_key="k"))

    def test_client_uses_an_explicit_timeout(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """B3 hardening (E7-D3): после обрыва туннеля полуоткрытые соединения
        пула не должны зависать на дефолтных 600 с openai."""
        constructed: list[dict[str, object]] = []

        class FakeAsyncOpenAI:
            def __init__(self, **kwargs: object) -> None:
                constructed.append(dict(kwargs))

        monkeypatch.setattr(openai, "AsyncOpenAI", FakeAsyncOpenAI)
        CachedAsyncOpenAI(make_client_cfg())
        assert constructed[0]["timeout"] == 300.0


class TestRetries:
    async def test_reasoning_effort_reaches_the_request_body(self) -> None:
        bodies: list[dict[str, object]] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            bodies.append(json.loads(request.content))
            return httpx.Response(200, json=chat_body())

        client = CachedAsyncOpenAI(
            make_client_cfg(reasoning_effort="low"),
            http_client=make_transport(handler),
        )
        await client.complete(messages(), temperature=0.3, max_completion_tokens=512)
        assert bodies[0]["reasoning_effort"] == "low"
        # без параметра поле не отправляется
        bodies.clear()
        client = CachedAsyncOpenAI(
            make_client_cfg(),
            http_client=make_transport(handler),
        )
        await client.complete(messages(), temperature=0.3, max_completion_tokens=512)
        assert "reasoning_effort" not in bodies[0]

    async def test_429_then_200_succeeds(self) -> None:
        attempts: list[int] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            attempts.append(1)
            if len(attempts) == 1:
                return httpx.Response(
                    429, json=error_body("rate limited", "rate_limit_error", "rate_limit_exceeded")
                )
            return httpx.Response(200, json=chat_body())

        fake_sleep = FakeSleep()
        client = CachedAsyncOpenAI(
            make_client_cfg(retry_times_sec=(0.1,)),
            sleep=fake_sleep,
            http_client=make_transport(handler),
        )
        completion = await client.complete(messages(), temperature=0.3, max_completion_tokens=512)
        assert completion.text == "ok"
        assert completion.from_cache is False
        assert (completion.prompt_tokens, completion.completion_tokens) == (10, 20)
        assert len(attempts) == 2
        assert fake_sleep.recorded == [0.1]

    async def test_persistent_400_raises_without_retries(self) -> None:
        attempts = 0

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            return httpx.Response(400, json=error_body("bad request", "invalid_request_error"))

        fake_sleep = FakeSleep()
        client = CachedAsyncOpenAI(
            make_client_cfg(), sleep=fake_sleep, http_client=make_transport(handler)
        )
        with pytest.raises(openai.BadRequestError):
            await client.complete(messages(), temperature=0.3, max_completion_tokens=512)
        assert attempts == 1
        assert fake_sleep.recorded == []

    async def test_exhausted_retries_re_raise_last_error(self) -> None:
        attempts = 0

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            return httpx.Response(500, json=error_body("boom", "server_error"))

        fake_sleep = FakeSleep()
        client = CachedAsyncOpenAI(
            make_client_cfg(retry_times_sec=(0.1, 0.2)),
            sleep=fake_sleep,
            http_client=make_transport(handler),
        )
        with pytest.raises(openai.InternalServerError):
            await client.complete(messages(), temperature=0.3, max_completion_tokens=512)
        assert attempts == 3
        assert fake_sleep.recorded == [0.1, 0.2]

    async def test_network_error_is_retried(self) -> None:
        attempts = 0

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise httpx.ConnectError("connection refused")
            return httpx.Response(200, json=chat_body())

        fake_sleep = FakeSleep()
        client = CachedAsyncOpenAI(
            make_client_cfg(retry_times_sec=(0.1,)),
            sleep=fake_sleep,
            http_client=make_transport(handler),
        )
        completion = await client.complete(messages(), temperature=0.3, max_completion_tokens=512)
        assert completion.text == "ok"
        assert attempts == 2
        assert fake_sleep.recorded == [0.1]

    async def test_generic_5xx_is_retried_by_status_code(self) -> None:
        attempts = 0

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            return httpx.Response(503, json=error_body("unavailable", "server_error"))

        fake_sleep = FakeSleep()
        client = CachedAsyncOpenAI(
            make_client_cfg(retry_times_sec=(0.1,)),
            sleep=fake_sleep,
            http_client=make_transport(handler),
        )
        with pytest.raises(openai.APIStatusError) as exc_info:
            await client.complete(messages(), temperature=0.3, max_completion_tokens=512)
        assert exc_info.value.status_code == 503
        assert attempts == 2
        assert fake_sleep.recorded == [0.1]


class TestRateLimits:
    async def test_peak_concurrency_is_capped(self) -> None:
        in_flight = 0
        peak = 0

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal in_flight, peak
            in_flight += 1
            peak = max(peak, in_flight)
            await asyncio.sleep(0.01)
            in_flight -= 1
            return httpx.Response(200, json=chat_body())

        client = CachedAsyncOpenAI(
            make_client_cfg(rate_max_simultaneous=2), http_client=make_transport(handler)
        )
        results = await asyncio.gather(
            *(
                client.complete(messages(), temperature=0.3, max_completion_tokens=512)
                for _ in range(6)
            )
        )
        assert peak == 2
        assert all(result.text == "ok" for result in results)

    async def test_min_delay_between_starts(self) -> None:
        fake_sleep = FakeSleep()

        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=chat_body())

        client = CachedAsyncOpenAI(
            make_client_cfg(rate_min_delay=0.05),
            sleep=fake_sleep,
            http_client=make_transport(handler),
        )
        await client.complete(messages(), temperature=0.3, max_completion_tokens=512)
        await client.complete(messages(), temperature=0.3, max_completion_tokens=512)
        assert len(fake_sleep.recorded) == 1
        assert 0 < fake_sleep.recorded[0] <= 0.05

    async def test_per_minute_window_waits(self) -> None:
        fake_sleep = FakeSleep()
        limiter = RateLimiter(
            min_delay=0.0,
            max_per_minute=2,
            max_simultaneous=10,
            window_seconds=0.1,
            sleep=fake_sleep,
        )
        for _ in range(2):
            await limiter.acquire()
            limiter.release()
        await limiter.acquire()
        limiter.release()
        assert len(fake_sleep.recorded) == 1
        assert fake_sleep.recorded[0] > 0

    async def test_stale_starts_are_dropped_without_sleep(self) -> None:
        now = 0.0

        def clock() -> float:
            return now

        fake_sleep = FakeSleep()
        limiter = RateLimiter(
            min_delay=0.0,
            max_per_minute=2,
            max_simultaneous=10,
            window_seconds=0.1,
            sleep=fake_sleep,
            clock=clock,
        )
        for _ in range(2):
            await limiter.acquire()
            limiter.release()
        now = 0.2  # both recorded starts are outside the window
        await limiter.acquire()
        limiter.release()
        assert fake_sleep.recorded == []

    async def test_sleep_failure_releases_the_semaphore(self) -> None:
        class FlakySleep:
            def __init__(self) -> None:
                self.fail_next = True

            async def __call__(self, delay: float) -> None:
                if self.fail_next:
                    self.fail_next = False
                    raise RuntimeError("sleep failed")

        sleep = FlakySleep()
        limiter = RateLimiter(
            min_delay=0.0,
            max_per_minute=1,
            max_simultaneous=10,
            window_seconds=60.0,
            sleep=sleep,
        )
        await limiter.acquire()
        limiter.release()
        with pytest.raises(RuntimeError, match="sleep failed"):
            await limiter.acquire()
        # The semaphore was released on the failure path: acquisition works again.
        await limiter.acquire()
        limiter.release()


class TestRequestAndLogging:
    async def test_request_body_mapping(self) -> None:
        captured: list[dict[str, object]] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            captured.append(json.loads(request.content))
            return httpx.Response(200, json=chat_body())

        client = CachedAsyncOpenAI(make_client_cfg(), http_client=make_transport(handler))
        await client.complete(
            [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
            temperature=0.3,
            max_completion_tokens=123,
        )
        body = captured[0]
        assert body["model"] == "gpt-4o-mini"
        assert body["max_tokens"] == 123
        assert body["temperature"] == 0.3
        assert body["messages"] == [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "u"},
        ]
        assert "api_key" not in body

    async def test_missing_usage_counts_as_zero(self) -> None:
        body = chat_body()
        del body["usage"]

        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=body)

        client = CachedAsyncOpenAI(make_client_cfg(), http_client=make_transport(handler))
        completion = await client.complete(messages(), temperature=0.3, max_completion_tokens=512)
        assert (completion.prompt_tokens, completion.completion_tokens) == (0, 0)

    async def test_api_key_never_appears_in_logs(self, caplog: pytest.LogCaptureFixture) -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=chat_body())

        client = CachedAsyncOpenAI(
            make_client_cfg(api_key="secret-key-123"), http_client=make_transport(handler)
        )
        await client.complete(messages(), temperature=0.3, max_completion_tokens=512)
        assert "secret-key-123" not in caplog.text


class TestIsRetryable:
    @staticmethod
    def _api_error(status: int) -> openai.APIStatusError:
        request = httpx.Request("POST", "http://test.local/v1")
        response = httpx.Response(status, request=request)
        return openai.APIStatusError("message", response=response, body=None)

    def test_4xx_statuses_are_not_retryable(self) -> None:
        for status in (400, 401, 403, 404, 430):
            assert _is_retryable(self._api_error(status)) is False

    def test_429_and_5xx_are_retryable(self) -> None:
        for status in (429, 500, 503):
            assert _is_retryable(self._api_error(status)) is True


class FakeCache:
    """B4 protocol stand-in; the real ResponseCache lands in infra/storage.py."""

    def __init__(self) -> None:
        self.store: dict[CacheRequest, Completion] = {}

    async def get(self, request: CacheRequest) -> Completion | None:
        cached = self.store.get(request)
        return replace(cached, from_cache=True) if cached else None

    async def put(self, request: CacheRequest, completion: Completion) -> None:
        self.store[request] = completion


class TestCacheProtocol:
    async def test_cache_hit_skips_network(self) -> None:
        attempts = 0

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            return httpx.Response(200, json=chat_body())

        cache = FakeCache()
        client = CachedAsyncOpenAI(
            make_client_cfg(), cache=cache, http_client=make_transport(handler)
        )
        first = await client.complete(messages(), temperature=0.3, max_completion_tokens=512)
        second = await client.complete(messages(), temperature=0.3, max_completion_tokens=512)
        assert attempts == 1
        assert first.from_cache is False
        assert second.from_cache is True
        assert first.text == second.text == "ok"

    async def test_temperature_change_is_a_miss(self) -> None:
        attempts = 0

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            return httpx.Response(200, json=chat_body())

        client = CachedAsyncOpenAI(
            make_client_cfg(), cache=FakeCache(), http_client=make_transport(handler)
        )
        first = await client.complete(messages(), temperature=0.3, max_completion_tokens=512)
        second = await client.complete(messages(), temperature=0.7, max_completion_tokens=512)
        assert attempts == 2
        assert first.from_cache is False
        assert second.from_cache is False
