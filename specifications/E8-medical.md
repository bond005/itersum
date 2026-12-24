# E8: Medical evaluation track (permissions first)

[Русский](E8-medical_ru.md) · PLAN row E8 · Spec v1.4: §9.1 (table 11), §8 (extras)

Goal: run the medical track on lm-eval — `mimic_repsum` as the core (F1-RadGraph) plus `mts_dialog`, `meqsum`, `mediqa_qa2019`, `meddialog_qsumm` — strictly after checking PhysioNet / MIMIC mirror terms; the track is marked blocked if permission is missing.

## Dependencies

E5 (`ItersumLM`, runner patterns), E1 (baseline arm for the F1-RadGraph comparison), `[med-eval]` extra (radgraph, bleurt — already declared in pyproject).

## Decisions (E8-D1)

- **Permissions gate.** Before any access or publication: check the PhysioNet DUA and the terms of the mirror (`dmacres/mimiciii-hospitalcourse-meta`) that `mimic_repsum` uses — permitted environment, redistribution and publication rights. The outcome is recorded as the first section of `reports/E8-medical.md` (+ru). If the check fails or is inconclusive → the whole track is marked **blocked**; no results are published, and the remaining tasks still run where their data is unrestricted (the runner takes a `--allow-mimic` flag that refuses to download MIMIC-derived data without it).
- **Tasks and splits.** Test splits by default: `mimic_repsum` (35 705 examples per §9.1) — with a fixed-seed subsample if budget-limited, the number of skipped (missing) examples recorded; `mts_dialog`, `meqsum`, `mediqa_qa2019`, `meddialog_qsumm`.
- **Metrics.** Native harness metrics reported verbatim (BLEU, ROUGE-1/2/L, BLEURT, BERTScore, F1-RadGraph where native); E2's `ours.*` metrics added alongside without averaging. F1-RadGraph must be ≥ the E1 truncated single-pass baseline on the same sample; a missing native metric is reported as a count, not silently dropped.
- **Runner.** `scripts/run_med_eval.py`: permission gate → per-task `simple_evaluate` runs → postprocessing → `reports/E8-medical.md` with the permission statement, task table, missing counts and the F1-RadGraph comparison.
- **Offline tests.** The gate logic (flag required / denied / allowed), the subsample determinism (seed → identical ID lists), and the missing-metric counting are unit-tested with fakes.

## Acceptance (PLAN E8)

Use test splits and a fixed MIMIC sample if budget-limited. Report missing counts. F1-RadGraph ≥ baseline. Mark blocked if permission is missing.
