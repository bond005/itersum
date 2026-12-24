# B3: Async OpenAI client with rate limits and retries

[Русский](B3-client_ru.md) · PLAN row B3 · Spec v1.4: §2.3, §7.1 `client.*`, §8 reliability

Goal: build `CachedAsyncOpenAI` in `infra/client.py` following the RAGU pattern: `OPENAI_BASE_URL` / `OPENAI_API_KEY`, rate and concurrency limits, retries for network errors, 429 and 5xx with the configured pauses. Tests simulate 429 → 200, persistent 400 and exhausted retries, and check delays and peak concurrency.

## Dependencies

- B1: `ClientConfig`, exceptions.
- B4: the cache. B3 defines the protocol and a `cache: ResponseCache | None` injection point; `None` (the default) disables the cache. The storage implementation lands in B4.

## Module contract

`infra/client.py`:

- `Completion` — frozen dataclass: `text: str`, `prompt_tokens: int`, `completion_tokens: int`, `from_cache: bool`.
- `CachedAsyncOpenAI(cfg: ClientConfig, *, sleep: Callable[..., Awaitable[None]] = asyncio.sleep, cache: ResponseCache | None = None, http_client: httpx.AsyncClient | None = None)`.
- `async complete(messages: list[dict[str, str]], *, temperature: float, max_completion_tokens: int) -> Completion`.
- `RateLimiter(min_delay, max_per_minute, max_simultaneous, window_seconds=60.0, sleep=...)` — standalone pacer, unit-testable with fake sleeps and a short window.

## Behavior

**Construction.** `base_url` comes from `ClientConfig` (env `OPENAI_BASE_URL` per B1), `api_key` from env `OPENAI_API_KEY`. A missing `api_key` raises `InvalidConfigError` with the variable name in the message (local endpoints set a dummy value). The client wraps `openai.AsyncOpenAI(base_url, api_key, http_client=...)`; the injected `http_client` allows deterministic offline tests with `httpx.MockTransport`. The client logs nothing; the API key never appears in log records.

**Request.** `complete()` sends one chat completion with `model`, `messages`, `temperature` and `max_tokens = max_completion_tokens` (the `max_tokens` name is the broadest OpenAI-compatible form; the config field keeps the spec name `max_completion_tokens`). `usage` from the response fills `prompt_tokens` / `completion_tokens`; missing usage counts as 0. `text` is the first choice's content (possibly empty; candidate rejection is D1). On success the response is stored in the cache when one is configured; `from_cache=True` when served from the cache.

The `openai` SDK is pinned to the 3.x line: it serves HTTP through `httpx2`, and the client injects `httpx2.AsyncClient` (a `MockTransport` in offline tests). The SDK's own retries are disabled (`max_retries=0`) so the retry policy below is the only one.

**Rate limiting.** Every network attempt goes through the pacer:

1. per-minute window: a deque of start times; if the window is full, sleep until the oldest start leaves it;
2. minimum delay between request starts: sleep the remainder of `min_delay` since the last start;
3. concurrency: `asyncio.Semaphore(max_simultaneous)`, released after the attempt.

Retries are attempts: each one passes through the pacer.

**Retries.** Retryable: network errors (`httpx.TransportError`, `openai.APIConnectionError`, `openai.APITimeoutError`) and server errors (429 via `openai.RateLimitError`, 5xx via `openai.InternalServerError` and other `APIStatusError` with `status_code >= 500`). Pauses come from `retry_times_sec` in order; exhaustion re-raises the last error. `BadRequestError` and other 4xx (except 429) are raised immediately without retries.

## Errors

- `InvalidConfigError` — missing `api_key` (message names `OPENAI_API_KEY`).
- Retryable errors after exhaustion — re-raised unchanged.
- Non-retryable client errors (400, 401, 403, 404) — raised on the first attempt.

## Testable examples

1. `api_key` unset (monkeypatched env without `OPENAI_API_KEY`) → `InvalidConfigError`, message contains `OPENAI_API_KEY`.
2. 429 → 200: `httpx.MockTransport` returns 429 then a 200 with content `"ok"`; `retry_times_sec=(0.1,)`, fake sleep; result: 2 attempts, `text == "ok"`, `from_cache=False`, sleep called once with `0.1`.
3. Persistent 400: exactly 1 attempt, `openai.BadRequestError` raised.
4. Exhausted retries: always 500, `retry_times_sec=(0.1, 0.2)` → 3 attempts, `openai.InternalServerError` raised, recorded sleeps `[0.1, 0.2]`.
5. Peak concurrency: `rate_max_simultaneous=2`, 6 parallel calls, transport handler records in-flight count (never > 2) and delays 10 ms; all 6 succeed.
6. Minimum delay: `rate_min_delay=0.05`, two sequential calls, fake sleep; the second call requests a sleep in `(0.0, 0.05]`.
7. Per-minute limit: `RateLimiter(max_per_minute=2, window_seconds=0.1)` standalone; three acquires → the third waits; recorded sleep ≥ 0.1 minus elapsed (fake sleep returns instantly).
8. Usage propagation: response `usage = {"prompt_tokens": 10, "completion_tokens": 20}` → `Completion(prompt_tokens=10, completion_tokens=20, from_cache=False)`.
9. The captured request body contains `max_tokens` equal to the passed `max_completion_tokens` and no `api_key` field.
10. `caplog` has no records containing the key after a run with `OPENAI_API_KEY="secret-key-123"`.

## Acceptance (PLAN B3)

Simulate 429 → 200, persistent 400 and exhausted retries. Check delays and peak concurrency.
