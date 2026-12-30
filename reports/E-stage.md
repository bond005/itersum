# Stage E. Readiness for controlled evaluation

[Русский](E-stage_ru.md)

[Work sequence](../specifications/PLAN.md) · [Current matrix](thresholds/E9-thresholds.md)

**In progress.** Begin E1-D6 and E5-D6 offline. Full runs await steps 1–4 of the plan. No pilot manifest, resume proof or controlled acceptance results yet.

## Evidence and gaps

- [E1](E1-paired.md) and [E6](E6-en-ladder.md): five tasks including QMSum, 150 IDs, 300 paired rows. E1-D6 and E1-D7 are implemented: length, budget, coverage, depth, forced-reduction markers and candidate counters are recorded; the question reaches both arms; manifests, cache isolation and resume work (end-to-end test with a fake server). Question delivery on real inputs and the 103-book split remain unverified. Preserve the [task aggregates](ladder/summary.json) for diagnostics only.
- E2–E5: [E4 controls](E4-ru-rescale.md) available. E5-D6 is implemented: `parse_qmsum_context` extracts the QMSum query and `payload_usable` accounts for the effective question. Verify metric hashes, live short-pair equivalence and loop cleanup. The engine cache separates loops but retains strong references.
- E7: [Gazeta and legal](ru/ru_deltas.json) 50+20 IDs, [fiction](ru-fiction.md) 10/30. Verify sources, additional works, calibration separation and paired reporting.
- [E8](E8-medical.md): four tasks measured; controlled MIMIC-III comparison pending. E9-D4/D5: `make_reports.py` only checks aggregates and writes English Markdown. `E9-statistics` and `E-error-analysis` are pending.
- [E10](../specifications/E10-longqa.md): API support only. No validated LIBRA inventory, populated registry, QA configs, pilot or `E10-longqa` report. Check native answer caps against the 64-token configuration floor before generation.

## Local checks, 2026-12-30

Python 3.12.3, `HF_HUB_OFFLINE=1 pytest -q -m 'not model'`: **535 passed**, 1 skipped, 6 deselected. The default coverage configuration excludes `evaluation/`. Live checks and mutation testing for the planned work are pending.

`ruff check src tests` passed. `mypy src/itersum tests/evaluation tests/test_api.py scripts/run_en_ladder.py scripts/run_ru_eval.py scripts/run_med_eval.py` passed (44 files). Repository-wide `mypy` reported 123 errors in 30 files; `ruff format --check src tests` flagged 29 files. Resolve these separately before claiming a clean full check.
