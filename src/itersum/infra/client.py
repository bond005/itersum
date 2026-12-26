"""OpenAI-compatible async client with rate limits and retries (B3, RAGU pattern).

The client never logs; the API key exists only inside the wrapped AsyncOpenAI
instance. Retry policy: network errors, 429 and 5xx only, pauses from
`retry_times_sec`; other errors raise on the first attempt. The SDK's built-in
retries are disabled (`max_retries=0`) so the policy here is the only one.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Protocol, cast

import httpx2 as httpx
import openai

from itersum.config import ClientConfig
from itersum.exceptions import InvalidConfigError


@dataclass(frozen=True)
class Completion:
    """One chat completion result with usage and cache status."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    from_cache: bool = False


@dataclass(frozen=True)
class CacheRequest:
    """Request identity used for caching; the storage key derives from it (B4)."""

    model: str
    messages: tuple[tuple[str, str], ...]
    temperature: float
    max_tokens: int
    reasoning_effort: str | None = None


class ResponseCache(Protocol):
    """Async response cache contract; implemented by infra/storage.py (B4)."""

    async def get(self, request: CacheRequest) -> Completion | None: ...
    async def put(self, request: CacheRequest, completion: Completion) -> None: ...


_RETRYABLE_EXCEPTIONS: tuple[type[BaseException], ...] = (
    openai.APIConnectionError,
    openai.APITimeoutError,
    openai.RateLimitError,
    openai.InternalServerError,
    httpx.TransportError,
)


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, _RETRYABLE_EXCEPTIONS):
        return True
    if isinstance(exc, openai.APIStatusError):
        return exc.status_code >= 500 or exc.status_code == 429
    return False


class RateLimiter:
    """Async pacer: per-minute window, minimum delay between starts, concurrency cap.

    The concurrency semaphore is taken first, then the start reservation
    (window + minimum delay + timestamp record) is serialized under a lock.
    `sleep` is injectable so tests check requested delays without waiting.
    """

    def __init__(
        self,
        min_delay: float,
        max_per_minute: int,
        max_simultaneous: int,
        window_seconds: float = 60.0,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._min_delay = min_delay
        self._max_per_minute = max_per_minute
        self._window_seconds = window_seconds
        self._sleep = sleep
        self._clock = clock
        self._starts: deque[float] = deque()
        self._last_start: float | None = None
        self._reservation_lock = asyncio.Lock()
        self._semaphore = asyncio.Semaphore(max_simultaneous)

    async def acquire(self) -> None:
        await self._semaphore.acquire()
        try:
            async with self._reservation_lock:
                await self._reserve_start()
        except BaseException:
            self._semaphore.release()
            raise

    def release(self) -> None:
        self._semaphore.release()

    async def _reserve_start(self) -> None:
        while True:
            now = self._clock()
            while self._starts and now - self._starts[0] >= self._window_seconds:
                self._starts.popleft()
            if len(self._starts) < self._max_per_minute:
                break
            await self._sleep(self._starts[0] + self._window_seconds - now)
            self._starts.popleft()  # it aged out during the sleep by construction
        now = self._clock()
        if self._last_start is not None:
            delay = self._min_delay - (now - self._last_start)
            if delay > 0:
                await self._sleep(delay)
                now = self._clock()
        self._last_start = now
        self._starts.append(now)


class CachedAsyncOpenAI:
    """Chat completion client: rate limit, retries, optional response cache."""

    def __init__(
        self,
        cfg: ClientConfig,
        *,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        cache: ResponseCache | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        if not cfg.api_key:
            raise InvalidConfigError(
                "client.api_key: set OPENAI_API_KEY (or pass api_key explicitly); "
                "local endpoints may use a dummy value"
            )
        if not cfg.base_url:
            raise InvalidConfigError(
                "client.base_url: set OPENAI_BASE_URL (or pass base_url explicitly)"
            )
        self._cfg = cfg
        self._sleep = sleep
        self._cache = cache
        # Явный таймаут: после обрыва туннеля к эндпоинту пул держит
        # полуоткрытые соединения, и дефолтные 600 с read-timeout openai
        # превращали каждый запрос в 10-минутное зависание (E7-D3: прогон
        # прозы встал на 2 часа без единого запроса).
        self._client = openai.AsyncOpenAI(
            base_url=cfg.base_url,
            api_key=cfg.api_key,
            max_retries=0,
            timeout=cfg.timeout_sec,
            http_client=http_client,
        )
        self._limiter = RateLimiter(
            min_delay=cfg.rate_min_delay,
            max_per_minute=cfg.rate_max_per_minute,
            max_simultaneous=cfg.rate_max_simultaneous,
            sleep=sleep,
        )

    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        max_completion_tokens: int,
    ) -> Completion:
        """Run one chat completion (with cache lookup and the retry/rate policy)."""
        request = CacheRequest(
            model=self._cfg.model,
            messages=tuple((message["role"], message["content"]) for message in messages),
            temperature=temperature,
            max_tokens=max_completion_tokens,
            reasoning_effort=self._cfg.reasoning_effort,
        )
        if self._cache is not None:
            cached = await self._cache.get(request)
            if cached is not None:
                return cached
        retries = len(self._cfg.retry_times_sec)
        attempt = 0
        while True:
            await self._limiter.acquire()
            try:
                completion = await self._attempt(messages, temperature, max_completion_tokens)
            except Exception as exc:
                if not _is_retryable(exc) or attempt >= retries:
                    raise
            else:
                if self._cache is not None:
                    await self._cache.put(request, completion)
                return completion
            finally:
                self._limiter.release()
            await self._sleep(self._cfg.retry_times_sec[attempt])
            attempt += 1

    async def _attempt(
        self, messages: list[dict[str, str]], temperature: float, max_tokens: int
    ) -> Completion:
        create_kwargs: dict[str, Any] = {
            "model": self._cfg.model,
            "messages": cast(Any, messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if self._cfg.reasoning_effort is not None:
            create_kwargs["reasoning_effort"] = self._cfg.reasoning_effort
        response = await self._client.chat.completions.create(**create_kwargs)
        content = response.choices[0].message.content or ""
        usage = response.usage
        return Completion(
            text=content,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            from_cache=False,
        )
