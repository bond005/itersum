# Stage E progress: evaluation tooling (2026-12-24)

Code deliverables of PLAN rows E1–E9 are implemented and tested; the data runs
remain operational steps (see "Remaining" below).

## Implemented and tested

| Row | Module / script | Offline tests |
|---|---|---|
| E1 | `evaluation/paired.py` (+ `TokenCounter.truncate` in `infra/tokens.py`), `scripts/run_paired.py` | truncation prefix/bounds, identical limits, per-ID error rows, reference guard, deltas, determinism |
| E2 | `evaluation/metrics.py`: `compute_metrics`, `BertsConfig`, `berts_config_hash`, disk cache, `preprocess_for_rouge` | table-9 routing, hand ROUGE values (10/11, 2/3, 10/11 on the real rouge-score), config-hash invalidation, multi-reference, error paths |
| E3 | `evaluation/windows.py` + routing in `compute_metrics` | hand-checked 511/1200-token aggregation, tail coverage, interval alignment, empty sides |
| E4 | `evaluation/baselines.py`, `scripts/generate_ru_baseline.py`, `scripts/test_bertscore_ru.py` | baseline JSON round-trip, seed determinism, control-pair ordering, file hash |
| E5 | `evaluation/lm_eval_backend.py` (`ItersumLM`), `evaluation/tasks/` include-pack, `scripts/run_lm_eval.py` | greedy overrides, `until` truncation, import guard, include-pack contract, `ours.*` postprocessing; **real-harness integration test** (`model`-marked): max_gen_toks and until verified through `simple_evaluate` |
| E6 | `evaluation/ladder.py`, `scripts/run_en_ladder.py` | allocation table (50/20/15/15/50 + full ultra), revision-pinning validation |
| E7 | `evaluation/ru_corpus.py`, `scripts/run_ru_eval.py` | manifest validation (ids, annotations, provenance, token range), ROUGE nonempty self-check (F1 = 1.0 on real rouge-score) |
| E8 | `evaluation/medical.py`, `scripts/run_med_eval.py` | permission gate states, mimic exclusion, F1-RadGraph extraction |
| E9 | `evaluation/report.py`, `scripts/make_reports.py`; engine addition: `UsageStats.rejected_candidates` / `accepted_candidates` (+ `CandidateResult.accepted`, `LevelUsage` fields) | full pass/fail matrix incl. exact 5% boundary, BLOCKED, NOT-RUN |

## Verified pitfalls

- rouge-score's stock tokenizer strips everything outside `[a-z0-9]`, Cyrillic
  included: identical Cyrillic pairs score F1 = 0.0. The RU scorer uses a
  Unicode-preserving tokenizer without Porter stemming (recorded in E2/E7
  specs and PLAN).
- The local conda environment (`env_for_vllm`, Python 3.10) hosts a real
  lm-evaluation-harness checkout (0.4.14.dev0) and rouge-score: the
  real-harness integration test and the real-rouge checks run there. The
  project suite itself runs in `.venv` (Python 3.12, floor ≥ 3.11 respected).

## Quality gates

- `.venv`: 336 passed, 3 skipped, 3 deselected; ruff and strict mypy clean.
- Coverage: `core/`+`scoring/` 98% lines (threshold 85%); `evaluation/` 95%.

## Data runs (2026-12-24)

- **E4** done: RU rescale baseline (200k pairs, mean 0.645286, sha256 recorded)
  and live validation on layers 20/23 — see `reports/E4-ru-rescale.md`.
- **E6** done: the EN ladder ran against the itersum qwen endpoint
  (`localhost:18118`); 5 tasks, results in `reports/ladder/summary.json`
  (allocation 50/20/15/15/50, revisions pinned).
- **E7** done: the two-annotator + adjudicator round closed with final
  references for all 20 legal documents; the Gazeta gold references are the
  dataset's own editorial summaries. The RU paired run finished
  (`reports/ru/ru_results.jsonl`, `ru_deltas.json`).
- **E1** done (EN run finished 23:52): 300 rows (150 pairs), all succeeded;
  artifacts in `reports/paired-en/`. Analysis: the baseline arm is
  `summarize_async` over the first `usable` tokens, so for documents that fit
  in `usable` (15808 tokens for the qwen config) the arms coincide by
  construction — 91/150 pairs are byte-identical (all `cnn_dailymail`,
  `multi_news`, most `gov_report`/`qmsum`; every identical pair has equal input
  token counts, confirming a no-op truncation). The discriminative subset is
  59 pairs (gov_report 4, qmsum 5, longbook_sum_eng 50). The RU run shows the
  same pattern: Gazeta (≤ 2.6k tokens) collapsed, the 20 legal documents
  discriminative. E9 must report E1 deltas on the discriminative subset.
  Long references (63/150 > 512 tokens) are handled by the E3 windowed
  BERTScore, not silently truncated. Two log warnings are accounted for:
  the 131072-token ones come from `TokenCounter.truncate` tokenizing full
  documents with the Qwen tokenizer (cosmetic); the single 530 > 512 warning
  comes from the DeBERTa readability scorer receiving a ~530-token chunk
  (a scoring event, not the metrics path) — recorded as a D3 observation:
  the readability scorer has no windowing for chunks over its 512 limit.

## Remaining (operational, not code)

1. E8: the four unrestricted medical tasks (`mts_dialog`, `meqsum`,
   `mediqa_qa2019`, `meddialog_qsumm`) are running per task against the
   freed endpoint (attempt 3 — see the E8 report for the run ledger);
   `mimic_repsum` stays BLOCKED.
2. E9: done — `reports/thresholds/E9-thresholds.md` (+ru) with the pass/fail
   matrix. Verdict: EN passes (ROUGE-2 0.1961, BERTScore +0.0112); RU misses
   both quality thresholds (ROUGE-2 0.0611, BERTScore +0.0027); rejection
   NOT-RUN (counters post-date the runs); RadGraph BLOCKED.
3. Housekeeping: commit the report artifacts and push `main` (now 27 commits
   ahead of `origin/main`).
