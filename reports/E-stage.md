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

Python 3.12.3, `HF_HUB_OFFLINE=1 pytest -q -m 'not model'`: **570 passed**, 1 skipped, 6 deselected. The default coverage configuration excludes `evaluation/`. Live checks and mutation testing for the planned work are pending.

## Pilot (plan step 4), 2026-12-30

Endpoints: EN `qwen` (Qwen2.5-7B-Instruct) — vLLM inside job 140648 on ngpu09 (GPU5, port 18207); RU `new` (meno-lite-0.2) — vLLM started 2026-12-30 on GPU0 of the same job, port 18103, wrapper `/storage2/bi/serve_meno_e.sh`, log `/storage2/bi/serve_meno_e.log`.

| Run | Documents | Rows | Outcome |
|---|---:|---:|---|
| `pilot-cnn_dailymail` | 2 | 4 | OK, zero delta (short) |
| `pilot-longbench_gov_report` | 2 | 4 | OK |
| `pilot-longbench_qmsum` | 2 | 4 | OK: query reached both arms |
| `pilot-qmsum-long` | 2 | 4 | OK: hierarchy depth 2, query in every fold |
| `pilot-longbook_sum_eng` | 2 | 4 | OK: ultra-long document |
| `pilot-ru-rest` | 4 | 8 | OK: Gazeta and legal |
| `pilot-ru-fic` | 1 | 2 | OK: novel with the plot prompt pack |

Verified on the pilot: E1-D6 fields, QMSum query delivery (single-pass and hierarchical), manifests and sealing, resume and rejection on changed input, cache isolation, candidate counters, rejection share from counters, bootstrap intervals, bilingual `E9-statistics` and the refusal of pilot runs to publish the acceptance matrix. Found and fixed: the fiction config `data/config_ru_meno_fiction.json` used the retired `{target_words}` placeholder; updated to the current template contract (B2-D3).

## Additional pilots, 2026-12-30 (continued)

**E8 (MIMIC-III):** the `mimic_repsum_local` pilot (10 examples) passed: generation through qwen, native BLEU/ROUGE/BLEURT/BERTScore and a standalone F1-RadGraph in the med-env (`/tmp/opencode/med-env`, transformers 4.49 + radgraph 0.1.18) — 5/10 pairs, F1-RadGraph 0.0544. Found and worked around: radgraph 0.1.18 is incompatible with transformers 5.x; the local `mimic_repsum_local` task and `scripts/score_radgraph.py` are recorded in E8-D2.

**E10 (QA):** pilots passed on both languages: EN `longbench_2wikimqa`/`longbench_hotpotqa`/`longbench_musique` (5 examples each, native qa_f1) and paired runs at 16k/4k (at 4k the hierarchy covers all 15 documents, depth 2, the question in every fold); RU `ru_2wikimultihopqa`/`librusec_mhqa` (5 examples each, native metrics) and paired runs at 16k/4k/2k — all 30 rows succeeded. Answers follow the evidence-only instruction.

Full-run resource estimates: EN — 203 documents (100 short/mid, 103 books), roughly 1 800–2 200 `itersum` generations, 1.5–3 h at current limits; RU — 100 documents (30 novels), roughly 700–900 generations, about an hour. Both endpoints are free within the job; job 140648 has about 3.5 days left.

`ruff check src tests` passed. `mypy src/itersum tests/evaluation tests/test_api.py scripts/run_en_ladder.py scripts/run_ru_eval.py scripts/run_med_eval.py` passed (44 files). Repository-wide `mypy` reported 123 errors in 30 files; `ruff format --check src tests` flagged 29 files. Resolve these separately before claiming a clean full check.
