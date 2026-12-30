# E1. Paired summarization

[Русский](E1-paired_ru.md) · [Plan](PLAN.md)

**Partial.** `evaluation/paired.py` runs both arms, records the E1-D6 fields (source length, budget, coverage, chunk count, depth, forced-reduction markers, candidate counters) and passes the question to both arms ([E5](E5-lm-eval.md)). `evaluation/runs.py` and `scripts/run_paired.py` implement E1-D7: manifests, sealed artifacts, cache isolation and resume. Remaining: the full comparison itself.

## E1-D1. Comparison

`scripts/run_paired.py` reads JSONL with unique IDs, text, reference and optional question. `run_paired(documents, config)` runs `summarize_async` twice per ID in one event loop. The baseline gets a prefix of at most `usable` tokens (configured tokenizer, one pass); `itersum` gets the full text. Keep the same question outside the prefix. Only [E2](E2-metrics.md) receives references after generation.

Freeze model, tokenizer, task instructions and limits across arms. EN: `Qwen2.5-7B-Instruct`; RU: `meno-lite-0.2`. Context 16 384, completion 512, overlap 10%, N=1 at every level, temperature 0. Record native task settings separately ([E5](E5-lm-eval.md)); never combine results from different limits into a pair.

## E1-D5, E1-D6. Rows and metrics

`paired_results.jsonl`: one `PairedRow` per `(id, method)`. Keep `summary`, output `length_tokens`, `requests`, `input_tokens`, `output_tokens`, `cache_hits`, `wall_time_s`, `error`. Add:

- `source_tokens`, `usable_tokens`, `length_ratio` ([E9](E9-thresholds.md)), `processed_source_tokens` (unique source coverage, excluding overlap);
- `chunk_count` (initial fragments), `depth` (fold levels including final, one for single pass), `warnings`, `forced_final`, `input_truncated` (forced reduction only; distinguish baseline prefix);
- `accepted_candidates`, `rejected_candidates` from usage over all levels, including recovery. Unknown counts stay null. Record cached and live time separately.

`compute_deltas(rows, documents, lang, metrics)` joins by ID. Write full-precision scores for both arms and `itersum − baseline` per metric to machine-readable output for [E9](E9-thresholds.md). Preserve errors and excluded IDs; continue with other documents. Respect [E8](E8-medical.md) restrictions on storage and publication.

## E1-D7. Reproducibility

Use `reports/runs/<run_id>/` locally for unrestricted data. Declare `pilot` or `acceptance`, task, language, expected IDs and source grouping keys before generation. Each arm row carries the run ID, task, ID and method. Store full-precision metrics per key in `metrics.jsonl` with the E2 configuration hash. Seal the manifest with file hashes after both arms finish. Pilot output cannot supply release metrics. Record the actual splitting algorithm and version; use a fresh cache namespace when provenance is missing.

Each run has a `manifest.json`: ID, time, Git revision and working tree state, harness and library versions, model and tokenizer revisions, settings without credentials, prompt hashes, actual dataset revisions, splits, seeds and IDs, metric settings and hashes, hardware and cache state. Isolate generation caches by model revision and generation configuration. Flush phase and document progress; checkpoint each arm. Resume only matching runs and skip completed keys.

## Acceptance

1. At 1 000 source tokens and `usable=800`, coverage is 800/1 000. A spy sees identical limits, no reference marker and no I1 overflow.
2. Two IDs, one failed arm → four rows, one paired delta. A restart produces no duplicates. Changing the model revision causes a cache miss.
3. Two accepted leaves, one rejected final and successful recovery → three accepted, one rejected, even with no candidate scores.
