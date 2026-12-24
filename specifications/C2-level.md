# C2: Processing one hierarchy level

[Русский](C2-level_ru.md) · PLAN row C2 · Spec v1.4: §5.2 steps 4, 6

Goal: teach `IterativeSummarizer` to process one hierarchy level: chunks are summarized concurrently (asyncio; the client's rate limiter caps simultaneity and rate), outputs are merged in **source order** with `[i]` markers, every rendered prompt (including the actual part numbers and positions) is budget-checked before any send. Completion order must not affect the merged order.

## Dependencies

- B2 (`render_prompt`, `POSITION_WORDS`, `WORDS_PER_TOKEN`, `ensure_budget`), B3 (client), C1 (`Chunk`, `ChunkPlanner`).
- D1 (later) replaces the single candidate per chunk with N candidates.

## Data model (internal)

```python
@dataclass(frozen=True)
class LevelSummary:
    chunk_index: int        # source position of the chunk (0-based)
    text: str               # the summary text

@dataclass(frozen=True)
class LevelResult:
    level: int
    summaries: tuple[LevelSummary, ...]   # source order, not completion order
    usage: LevelUsage
```

`IterativeSummarizer` gains:

- `async process_level(chunks: Sequence[Chunk], level: int) -> LevelResult` — resolves language and builds the counter from the config (as in the single-step path); N must be 1 (N > 1 raises `NotImplementedError`, replaced by D1).
- `merge_level(result: LevelResult) -> str` — pure function.

`summarize()` for inputs over `usable` still raises `NotImplementedError` in this row (the recursion loop is C3); the single-step path is unchanged.

## Behavior

**Phase 1 — render and check (before any send).** For each chunk, sequentially: the leaf prompt is rendered with `part = chunk.index + 1`, `total = M`, `position` localized from `chunk.position` via `POSITION_WORDS[lang]`, `target_words = max(30, int(counter(chunk.text) * WORDS_PER_TOKEN))`, `text = chunk.text`. The full prompt (system + leaf) is counted and `ensure_budget` runs: a violation raises `BudgetViolationError` before **any** request is sent (I1 includes the actual markers and positions, not the representative ones).

**Phase 2 — concurrent map.** All chunks are sent via `asyncio.gather`, which returns results in task (source) order regardless of completion order; the client's `RateLimiter` enforces `rate_max_simultaneous` and the per-minute window. `LevelResult.summaries` is in source order.

**Merge (C2-D1, marker format).** Each summary is prefixed with its 1-based marker on the same line: sections `[i] {text}`, joined by `"\n\n"`:

```text
[1] first summary

[2] second summary
```

**Usage.** `LevelResult.usage` is a `LevelUsage(level, requests, input_tokens, output_tokens)` accumulated from the per-call completions (`UsageStats.add_completion` semantics: cache hits add tokens but no request).

## Testable examples

1. Reverse completion order: the transport delays the first chunks most (the last chunk answers first); the merged text is still in source order with ascending markers.
2. Positions: captured prompts of a 3-chunk level contain `part 1 / 3` and `beginning`, `part 2 / 3` and `middle`, `part 3 / 3` and `end`; for RU text with `language="auto"` the localized words (`часть 1 из 3`, `начало`/`середина`/`конец`) appear.
3. I1 with markers: an `ensure_budget` spy records every prompt count; each is ≤ `max_input_tokens − max_completion_tokens`, and the number of checks equals the number of chunks.
4. A budget violation in phase 1 propagates as `BudgetViolationError` with **zero** sends (the transport records no requests).
5. Marker format: `merge_level` output is exactly `"[1] a\n\n[2] b"` for two summaries.
6. Usage: one level of 3 chunks with a fixed transport reports `LevelUsage(level=0, requests=3, ...)` with the summed token counts; a second identical run against a cache reports `requests=0, cache_hits=3` (B4 semantics).
7. `n_candidates > 1` raises `NotImplementedError` (message names D1); `summarize()` on an over-`usable` input raises `NotImplementedError` naming C3 (message updated from C2).

## Acceptance (PLAN C2)

Complete calls in reverse order. Check order, prompt positions and I1 including markers.
