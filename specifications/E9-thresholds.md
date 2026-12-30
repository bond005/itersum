# E9. Evaluation and release criteria

[Русский](E9-thresholds_ru.md) · [Plan](PLAN.md)

**Partial.** `evaluation/statistics.py` selects the primary population, computes paired deltas, bootstrap intervals with source grouping, win/tie/loss shares and the rejection share. `evaluation/e9_assembly.py` and `scripts/make_e9_reports.py` validate run inventories and build the bilingual statistics and the threshold matrix. E9-D5 (error analysis, verdicts) remains.

## Authoritative results

`reports/thresholds/thresholds.json` holds the single active `EvaluationInputs` snapshot. Both [matrix translations](../reports/thresholds/E9-thresholds.md) refer to it. Until a controlled run is accepted, missing values are `null`. `medical_blocked=false` says only that no restriction was recorded for this assessment. Inputs under `archive/` and samples without manifests cannot populate this file. `NOT-RUN` means there is no usable measurement for the specified population, including missing counters or a pending run. It prevents closure for a required check.

E9-D4 must select explicit manifest IDs for EN, RU and medical evaluation, include the input hashes and exclusion reasons in `E9-statistics`, and publish JSON and both translations together after validation. No selection by date or score. Reject incomplete planned ID inventories (203 EN, 100 RU), missing lengths, mixed revisions within a task and duplicate method rows. Recorded failures count towards the inventory but contribute no delta. Use `source_tokens > usable_tokens` directly. Match repeated source IDs for bootstrap resampling; never append the 50-book sample to the full split. Run the current single-language `make_reports.py` only in a scratch directory: exit code 0 can include `NOT-RUN`.

## E9-D3. Population

Before generation compute `R = source_tokens / usable_tokens` using [E1](E1-paired.md) and [E5](E5-lm-eval.md). Include every [E6](E6-en-ladder.md) and [E7](E7-ru-corpus.md) ID with `R > 1` in its language’s primary population, even when predictions match. Score only complete pairs; report planned, successful and excluded IDs and reasons. Use one paired difference per ID, no task weighting. Report the full sample, unique-book sensitivity and breakdowns by task, language, genre, actual depth and R. Keep [E8](E8-medical.md) and [E10](E10-longqa.md) outside the primary populations.

| R | Group |
|---|---|
| `R ≤ 1` | Short, equivalence control |
| `1 < R ≤ 2` | Moderately long |
| `2 < R ≤ 4` | Long |
| `4 < R ≤ 16` | Very long |
| `R > 16` | Extremely long |

## E9-D1, E9-D2. Criteria

`check_thresholds(EvaluationInputs) -> ThresholdReport` is pure. Compare unrounded values. Measured criteria yield `PASS` or `FAIL`. Missing evidence or an empty denominator → `NOT-RUN`. A documented [E8](E8-medical.md) access restriction → `BLOCKED`, reported separately from release failures.

- EN and RU separately: mean paired raw [E2](E2-metrics.md) BERTScore F1 delta ≥ +0.01. Keep optional [E4](E4-ru-rescale.md) normalized results separate.
- Rejection ≤5% across [E1](E1-paired.md) `itersum` generations on the full EN/RU sample. Sum `rejected_candidates` and `accepted_candidates` over all levels and retries, report both and divide rejected by their sum. Incomplete counters → `NOT-RUN`. Report baseline counts separately.
- [E8](E8-medical.md) F1-RadGraph ≥ paired baseline. ROUGE-2 F1 is `INFO` when available: RU 0.12, EN GovReport 0.15. Keep native ROUGE-L separate.

## E9-D4. Statistics

Pilot mode validates its declared subset and writes to a separate directory. Acceptance mode requires the complete inventory. Before calculating a share, handle a zero denominator. Tests must cover `0/0` without an exception and partial counters without an inferred zero.

`scripts/make_reports.py` validates manifests and joins primary records by run, task, ID and method. Reject duplicates and incompatible settings. Derive aggregates without manual input. For each metric report both methods, mean and median delta, standard deviation, win/tie/loss shares and 95% paired bootstrap interval for the mean (10 000 replicates, fixed recorded seed, 2.5/97.5 percentiles). Resample whole source documents with all dependent pairs together. Mark unavailable estimates explicitly.

Report failures, forced reductions, candidate counts, requests, tokens in/out, cache hits and elapsed time. Separate replays from live runs. Plot quality and wins by R, quality by depth, consumption and time by length, gain versus extra cost. Write `reports/thresholds/thresholds.json` and paired EN/RU reports `thresholds/E9-thresholds`, `E9-statistics` with run IDs and metric hashes.

## E9-D5. Analysis and acceptance

In `E-error-analysis`, inspect large gains and losses, missing endings, causal links, names, numbers, invented facts, truncation and QA failures. Trace examples to the affected folds where available. In `E-stage`, summarize limits, remaining release failures and G1 hypotheses.

- For `usable=1 000`, lengths 1 000 and 1 001 with deltas 0 and +0.012 yield primary +0.012 and full +0.006. A tied long pair stays included.
- +0.010 passes, +0.009 fails. Rejected/accepted 5/95 passes, 6/94 fails, 0/0 is unmeasured. GovReport 0.149 and 0.151 both yield `INFO`. Same inputs and seed → identical statistics in both languages.
