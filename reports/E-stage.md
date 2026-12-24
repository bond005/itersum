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

## Remaining (operational, not code)

1. E4: generate the RU rescale baseline (Gazeta + Russian Wikipedia sentence
   corpora, 200k pairs) and run `scripts/test_bertscore_ru.py` (layers 20/23).
2. E6: download the ladder datasets, pin revisions in `data/ladder_config.json`,
   run the ladder against a real LLM endpoint.
3. E7: freeze the Gazeta sample (50 articles ≥ 8k tokens), assemble 20 legal
   documents with provenance, run the two-annotator + adjudicator protocol.
4. E8: check the PhysioNet DUA and the MIMIC mirror terms; run the track or
   mark it BLOCKED.
5. E9: feed measured numbers into `scripts/make_reports.py` and publish
   `reports/E9-thresholds.md`.
