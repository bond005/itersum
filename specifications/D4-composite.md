# D4: Composite scoring and winner selection

[Русский](D4-composite_ru.md) · PLAN row D4 · Spec v1.4: §5.2 step 5, §7.2 I4, §7.4

Goal: `scoring/composite.py` normalizes grammar and readability within the candidate batch of one chunk (min-max), applies the configured weights and selects the winner by the maximum composite score. Invariant I4: ties resolve to the candidate with the lower temperature index, regardless of completion order. N=1 skips scoring entirely; repeated inputs hit the per-text caches of D2/D3; scoring runs off the asyncio loop.

## Dependencies

- D1 (`CandidateSelector`, rejection), D2/D3 (grammar/readability scorers with their caches), B1 (`weights`, `CandidateScore`).
- The hf backend is the only backend (the spacy option was removed with F1-D22).

## Decisions (D4-D1)

- **Full generation.** D1's lazy generation ends: all N candidates are generated (rejection still drops defective ones pre-scoring); scoring applies to the accepted subset. The recovery candidate (0.2, N=1) is chosen without scoring when it is the only accepted one.
- **Normalization.** Min-max within the accepted batch, separately per metric. Zero range (`hi == lo`) normalizes to 0.5 for every candidate (neutral, no discrimination).
- **Composite.** `S = w_g · norm(grammar) + w_r · norm(readability)` with the configured `weights` (default 0.5/0.5). RU readability uses the D3 proxy; EN uses the D3 model.
- **Winner.** The accepted candidate with the maximum composite wins; ties resolve to the lowest temperature index (I4). With exactly one accepted candidate, scoring is skipped (N=1 semantics) and `scores` is empty.
- **Backend.** `scoring.backend` accepts `"hf"`/`"auto"` only; the `"spacy"` option was removed with F1-D22 (the distilled spaCy pipeline is retired; the config rejects the value). Scoring requires `transformers` importable; otherwise `InvalidConfigError` naming the `itersum[scoring]` extra. The check is cheap (`importlib.util.find_spec`) and runs only when scoring is actually needed.
- **Reporting.** `LevelResult` gains `candidate_scores: tuple[tuple[CandidateScore, ...], ...]` aligned with its summaries (default `()`); the engine fills `SummaryResult.candidate_scores[level][chunk_index]`, including the final fold level and the single-step path (level 0, chunk 0).

## Testable examples

1. Min-max normalization: scores (0.2, 0.6, 0.8) → (0.0, 2/3, 1.0); zero range → (0.5, 0.5).
2. Weights: `weights=(0.6, 0.4)` → composite `0.6·norm_g + 0.4·norm_r`.
3. Winner: three candidates with scripted composite scores → the maximum wins; equal composites → the lowest temperature index wins.
4. Completion order: a fake client completes the last candidate first; the winner is still deterministic by scores (I4).
5. N=1: the composite scorer is never constructed/called; `scores` is empty.
6. Rejection: defective candidates are dropped before scoring (the fake composite records only accepted texts).
7. Reporting: `process_level` and `summarize` populate `candidate_scores` per level/chunk, tuples `(temperature, grammar, readability, composite)`; the final fold and the single-step path report their scores too.
8. Backend guards: `scoring.backend="spacy"` → `InvalidConfigError` at config validation; `find_spec` stubbed to `None` with accepted candidates > 1 → `InvalidConfigError` naming `[scoring]`.
9. Zero range end-to-end: all accepted candidates get equal grammar scores → composites tie → I4 picks the first temperature.

## Acceptance (PLAN D4)

I4: lower temperature index wins ties regardless of completion order. N=1 skips scoring. Repeated inputs hit cache.
