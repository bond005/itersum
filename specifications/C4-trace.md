# C4: Trace and partial failure recovery

[Русский](C4-trace_ru.md) · PLAN row C4 · Spec v1.4: §7.3 (tree), §8 reliability

Goal: with `trace=True`, record the summary tree (levels, chunks, summary→chunk links, per-level usage) in `SummaryResult.tree`; with `trace=False` the tree stays `None`. A failed chunk is retried once with N=1 and temperature 0.2; a repeated failure surfaces as an exception.

## Dependencies

- B1 (the `SummaryTree` placeholder in `result.py` is replaced by the real structure), C2/C3 (`process_level`, the loop).
- D1 (later) keeps the retry contract when N candidates replace the single one.

## Data model (C4-D1, replaces the B1 placeholder)

```python
@dataclass(frozen=True)
class ChunkTrace:
    index: int
    text: str
    start: int
    end: int

@dataclass(frozen=True)
class SummaryTrace:
    chunk_index: int
    text: str
    retried: bool = False

@dataclass(frozen=True)
class LevelTrace:
    level: int
    chunks: tuple[ChunkTrace, ...]       # the level's input chunks, source order
    summaries: tuple[SummaryTrace, ...]  # aligned with chunks by position
    usage: LevelUsage

@dataclass(frozen=True)
class FinalTrace:
    text: str
    usage: LevelUsage

@dataclass(frozen=True)
class SummaryTree:
    levels: tuple[LevelTrace, ...]  # map levels only
    final: FinalTrace
```

`SummaryResult.tree` is populated only when `trace=True`; otherwise `None`. Source links are recoverable transitively: level-0 chunks carry offsets into the source (`chunk.text == source[start:end]`), level k+1 chunks carry offsets into the level-k merged text (C3), and `summary.chunk_index` links each summary to its chunk. Total usage is recoverable: `Σ levels[i].usage + final.usage` equals `result.usage` totals.

## Behavior

**Trace.** The loop records one `LevelTrace` per map level (chunks + aligned summaries with the `retried` flag + `LevelUsage`); the final fold becomes `FinalTrace(text, usage)`. The single-step path with `trace=True` yields a tree with `levels == ()` and the final trace only. The `trace` check no longer raises `NotImplementedError` anywhere.

**Recovery.** In `process_level`, every chunk gets exactly one recovery attempt: if `client.complete` raises (after the client's own retries), the call is repeated once with `temperature = 0.2` (N=1) and the summary is marked `retried=True`. A second failure raises — the repeated failure surfaces as an exception. The failed attempts contribute no usage; only the successful completion counts.

## Testable examples

1. Recovery: a chunk fails persistently for the client (its retries exhausted) and succeeds on the engine's 0.2 retry; captured request temperatures for that chunk end with `0.2`; the corresponding `SummaryTrace.retried` is true; level usage counts one successful completion.
2. Repeated failure: a chunk keeps failing at both temperatures → the exception surfaces; the chunk's total attempt count is client retries + 1 recovery + client retries (no third engine attempt).
3. `trace=True`, hierarchical: `tree.levels` has one entry per map level; level-0 `chunk.text == source[start:end]`; `tree.final.text == result.text`; `Σ levels.usage + final.usage` equals `result.usage`.
4. `trace=False`, hierarchical: `result.tree is None` (already asserted end-to-end in C3; kept).
5. Single-step with `trace=True`: `tree.levels == ()`, `tree.final.text == result.text`.
6. Recovery flag is visible in the tree.
7. Level-1 links: with two map levels, a level-1 `chunk.text` equals `merged_level0[start:end]` (transitive source links).

## Acceptance (PLAN C4)

Recover source links and total usage from trace. Surface repeated failure. Omit tree for `trace=False`.
