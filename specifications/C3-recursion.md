# C3: Bounding the recursion

[Русский](C3-recursion_ru.md) · PLAN row C3 · Spec v1.4: §5.2 step 7, §7.2 I2, A2 D2a/D2b

Goal: wire the hierarchy loop into `summarize()`: level 0 chunks the source; every level summarizes concurrently (C2); summaries move to the next level without repeated overlap; `max_depth`, I2 progress and the forced final fold bound the recursion. Every path terminates and respects I1 through the final pass.

## Dependencies

- B5/C2 (single pass, `process_level`, `merge_level`), C1 (`ChunkPlanner`, `split_sentences`), A2 (D2a re-split, D2b truncation).
- C4 (later) fills `SummaryResult.tree`; D1 (later) replaces N=1.

## Decisions recorded (C3-D1)

1. **Level input size.** `input_tokens(0) = counter(source)`; `input_tokens(k+1) = merged_tokens(k)` (the merged text with markers, which is what level k+1 consumes). `compression = merged_tokens(k) / input_tokens(k)`.
2. **Loop** (step 7): after level k, if `merged_tokens ≤ usable` → final fold. Else if `compression ≥ min_compression_ratio` or `merged_tokens > input_tokens` (growth) → warning + forced final fold (I2). Else if `k + 1 ≥ max_depth` → forced final fold. Else build level k+1.
3. **Level k+1 chunks.** One chunk per summary, with `text` = the summary text and `start`/`end` offsets into the merged text of level k (spans computed by `merge_level_with_spans`). A single summary longer than `usable` is re-split (D2a) with `ChunkPlanner(overlap_ratio=0.0)` (no overlap, hard splits with warnings); sub-chunk offsets shift by the summary's span start. All indexes and positions are recomputed over the assembled list.
4. **Forced final fold** (D2b): if the merged text still exceeds `usable`, it is truncated from the head to exactly `usable` tokens (`truncate_to_tokens`, added to `core/chunker.py`) with a warning; then the final fold runs the single-pass path (final template, I1 checked again). The depth limit itself is silent policy; only stagnation/growth and truncation warn.
5. **Final fold level**: `SummaryResult.usage.per_level` carries one `LevelUsage` per processed level plus one for the final fold (level `k+1`). The single-step path (input within `usable`) keeps `per_level = ()`.

## Behavior

`summarize()` for inputs over `usable`: build the counter, chunk the source with the configured overlap (`chunk_size = usable`), collect chunker warnings, then run the loop above; the final `SummaryResult` aggregates: `text` = final fold output, `usage` = totals with `per_level`, `warnings` = chunker + stagnation + truncation + tokenizer fallback + cache warnings, `candidate_scores = {}` (D1), `tree = None` (C4).

## Testable examples

1. Termination when the merge fits: a source of ~3×`usable` with fake level summaries shrinking to ≤ `usable` → one level + a final fold; `per_level` has two entries; the final request's payload contains the merged summaries.
2. Depth limit: `max_depth=2` with summaries that never fit and never stagnate → exactly 2 levels, then the forced final fold; no stagnation warning.
3. Stagnation boundary: `min_compression_ratio=0.95`; scripted compressions of 94% / 95% / 96% → 94% continues to the next level (two `process_level` calls, no warning); 95% and 96% force the final fold after one level with a warning naming the compression.
4. Growth: summaries whose merged total exceeds the level input → warning + forced final fold after one level.
5. Overloaded summary re-split (D2a): one level-0 summary of ~2.5×`usable` without punctuation → level 1 receives hard pieces of `usable` tokens, adjacent pieces contiguous (no overlap), chunker hard-split warnings in the result.
6. End-to-end I1 through the final pass: real prompts and a fixed transport; an `ensure_budget` spy records every check (one per chunk plus the final fold); all recorded counts ≤ `max_input_tokens − max_completion_tokens`; `per_level` requests match the expected chunk count; final text is the transport's answer.
7. `truncate_to_tokens`: a 250-token text truncated to 100 tokens is a prefix of the source with exactly 100 tokens.
8. Single-step path unchanged: input within `usable` → `per_level == ()`.

## Acceptance (PLAN C3)

Test 4/5/6% compression, growth and the depth limit. Every path terminates and respects I1 through the final pass.
