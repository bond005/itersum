# E1: Paired comparison against the truncated single-pass baseline

[Русский](E1-paired_ru.md) · PLAN row E1 · Spec v1.4: §5.2 steps 2–3a, §9.2 table 13 (baseline definition)

Goal: `evaluation/paired.py` compares the full hierarchical run with the §9.2 baseline — one pass over the first `usable` tokens of the same document, truncated with the configured tokenizer. One frozen `SummarizerConfig` drives both arms; gold references never reach generation; the report has per-ID rows (length, cost, time, errors) and metric deltas via E2.

## Dependencies

- B1/B5 (`summarize`/`summarize_async`, `SummaryResult`, `UsageStats`), B2 (`payload_usable`, `TokenCounter`), B4 (disk cache → reproducible reruns), E2 (`compute_metrics` for deltas), E9 (threshold report consumes the output).

## Decisions (E1-D1)

- **Baseline = truncated single pass.** The baseline arm is `summarize(truncate_first_tokens(text, usable), config)` with the *same* config (same temperatures, N, scoring). `usable = config.payload_usable()` — the very number the engine computes. Truncation is token-based with the config's `TokenCounter`, never character-based, and always keeps a prefix.
- **One config, two arms.** No setting differs between arms; `max_completion_tokens` is identical, so length and cost comparisons are fair by construction.
- **References out of generation.** A document is `PairedDocument(id, text, reference)`; the reference is consumed only by E2 after both arms finished. A test-level guard asserts no prompt sent to the client contains the reference string.
- **Per-ID error containment.** Each (id, method) pair runs in its own try/except; a failure becomes a row with `error` and empty metrics, and the run continues. Deltas (and E9 thresholds) use only IDs where both arms succeeded; excluded IDs are listed.
- **Report schema.** `PairedRow(id, method, summary, length_tokens, requests, input_tokens, output_tokens, cache_hits, wall_time_s, error)`. `run_paired(documents, config) -> tuple[PairedRow, ...]`; `compute_deltas(rows, lang, metrics=...) -> PairedReport` joins rows per ID and adds per-metric deltas (itersum − baseline) from E2. The report header pins: model, tokenizer backend/name, config JSON via `to_json()` (credentials excluded by B1), git revision, platform/hardware, date.
- **Async and wall time.** Both arms run through `summarize_async` in one event loop; wall time is measured per (id, method) around the call; totals per method go into the report.
- **File layout.** Runnable logic in `src/itersum/evaluation/paired.py`; CLI runner `scripts/run_paired.py` reads a JSONL of `{id, text, reference}` and writes `paired_results.jsonl` plus a Markdown report (E9 consumes it).

## Testable examples

1. Token truncation: a fake tokenizer (1 token per word) truncates a 1000-word text to exactly `usable` words; the result is a prefix and never exceeds `usable`.
2. Identical limits: a spy client records every prompt of both arms; each prompt respects I1 (`prompt_tokens + max_completion_tokens <= max_input_tokens`), and both arms share the same `max_completion_tokens`.
3. Per-ID rows: two documents, the baseline of #2 fails with a scripted error → four rows, error text on the failed pair, the run completes.
4. Reference guard: a document whose reference is a distinctive string → the spy client asserts it never appears in any prompt of either arm.
5. Deltas: an E2 scorer scripted with fixed per-pair F1 → `compute_deltas` returns per-ID per-metric deltas only over IDs where both arms succeeded; the half-failed ID is reported as excluded.
6. Determinism: two `run_paired` calls with a scripted client → identical rows (the second run is cache hits; B4 semantics keep usage identical).

## Acceptance (PLAN E1)

Both methods use identical documents and limits. Report length, cost, time, errors and metric deltas per ID. References stay out of generation.
