# B4: Response cache and cost tracking

[Русский](B4-storage_ru.md) · PLAN row B4 · Spec v1.4: §7.1 `client.cache_dir`, §8 reliability, security

Goal: implement the disk cache in `infra/storage.py`, keyed by model, request and generation settings, and wire cost tracking (calls, hits, tokens) through `UsageStats`. With caching enabled, a replay needs no network; changing the temperature causes a miss. Logs, cache and traces contain no API key.

## Dependencies

- B1: `UsageStats` fields, `ClientConfig.cache_dir`.
- B3: the `ResponseCache` protocol and the `cache` injection point of `CachedAsyncOpenAI`.

## Module contracts

| Module | Content |
|---|---|
| `infra/storage.py` | `make_cache_key(request: CacheRequest) -> str`; `DiskResponseCache` (async get/put, atomic writes, per-instance `warnings`); `build_cache(cache_dir)` — the B4 implementation of the B3 `ResponseCache` protocol |
| `itersum/result.py` | `UsageStats.add_completion(c: Completion) -> UsageStats` — returns a new instance (the dataclass stays frozen) |

## Cache

**Key.** `sha256` hex digest of `json.dumps(request, sort_keys=True, ensure_ascii=False)` where `request = {"model", "messages", "temperature", "max_tokens"}`. Key order in the dict is irrelevant; the key covers the model, the full request content and the generation settings. Temperature is part of the key, so a change of temperature is a miss by construction.

**Layout.** One file per entry: `cache_dir/<key>.json` with `{"text", "prompt_tokens", "completion_tokens"}`. Writes are atomic (temp file + `os.replace`); no temporary files remain. `get` is a read; `put` overwrites. File IO runs via `asyncio.to_thread`; the async interface matches the B3 protocol.

**Disabled cache.** `cache_dir=None` (or an explicit `None` cache object): no files are created and no lookups happen.

**Replay.** A cached completion is returned with `from_cache=True` and its stored usage; the client does not touch the network. A fresh client instance pointed at a transport that raises on any call must still serve the cached run.

**Secrets.** The key derives from request content only; no headers, no auth. Test: after a run with `OPENAI_API_KEY="secret-key-123"`, no file name or content under `cache_dir` contains the key bytes, and `caplog` has no records with it.

## Cost tracking

`UsageStats` (frozen, B1) gains one method:

- `add_completion(c: Completion) -> UsageStats`: `requests += 1` only when `not c.from_cache`; `cache_hits += 1` when `c.from_cache`; `input_tokens` / `output_tokens` accumulate `c.prompt_tokens` / `c.completion_tokens` in both cases (a replay therefore reports usage identical to the original run).

The engine (C2) aggregates per level; `per_level` stays empty in stage B.

## Errors

- Corrupt cache file (invalid JSON, wrong schema): the entry is treated as a miss and overwritten; a warning is recorded. A corrupt entry never crashes the run.
- Cache IO errors (`PermissionError`, `OSError`) on `put`: the run continues uncached, a warning is recorded; on `get`: treated as a miss.

## Testable examples

1. `make_cache_key` is deterministic: same dict → same key; dict key order irrelevant; different `temperature` → different key.
2. Round-trip: put then get → equal `Completion`.
3. Hit: two identical `complete()` calls → 1 network send, second result `from_cache=True`, identical text and usage.
4. Replay offline: transport that raises on any call; a previously cached run succeeds with identical result.
5. Temperature change → miss: second call with `temperature=0.7` hits the network.
6. No API key: files under `cache_dir` (names and bytes) contain no `secret-key-123`; `caplog` clean.
7. `cache_dir=None` → no files created.
8. `UsageStats.add_completion`: miss (10/20) then hit → `requests=1`, `cache_hits=1`, `input_tokens=20`, `output_tokens=40`.
9. Corrupt entry: a cache file with `{invalid` is overwritten by the next run; the run succeeds.

## Acceptance (PLAN B4)

With caching enabled, replay needs no network. Changing temperature causes a miss. Logs, cache and traces contain no API key.
