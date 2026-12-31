# Stage E. Controlled evaluation results

[Русский](E-stage_ru.md)

[Work sequence](../specifications/PLAN.md) · [Threshold matrix](thresholds/E9-thresholds.md) · [Statistics](E9-statistics.md) · [Error analysis](E-error-analysis.md)

**The experimental stage closed 2026-12-30/31.** All mandatory runs completed, measurements are reproducible, verdicts are recorded. Two §9.2 semantic criteria are unmet (a measured FAIL remains a 1.0.0 requirement; G3 checks release readiness separately).

## §9.2 verdicts

| Check | Status | Value |
|---|---|---|
| Δ BERTScore EN (R > 1) | **FAIL** | +0.0086 (threshold +0.01; CI [+0.0048; +0.0122]) |
| Δ BERTScore RU (R > 1) | **FAIL** | +0.0080 (threshold +0.01; CI [+0.0010; +0.0152]) |
| Rejection share | **PASS** | 0 / (0+2416) |
| F1-RadGraph ≥ baseline | **PASS** | 0.0803 = 0.0803 (all 500 MIMIC examples fit the window; the arms are byte-identical) |
| ROUGE-2 | INFO | EN GovReport 0.1472; RU NOT-RUN (no GovReport task in the RU track) |

## Results and gaps

- [E1](E1-paired.md)/[E6](E6-en-ladder.md): controlled runs complete — 203 EN IDs (cnn 50, gov 20, multi 15, qmsum 15, all 103 books), 0 failures. E1-D6/D7 are implemented and covered by an end-to-end test.
- E2–E5: [E4 controls](E4-ru-rescale.md) retained; E5-D6 works (QMSum query and question budget); per-loop resources are separated. The engine cache separates loops but keeps strong references — noted for G1/G2.
- E7: [Gazeta and legal](ru/ru_deltas.json) 50+20 IDs and [fiction](ru-fiction.md) 30 works ran in acceptance mode — 100 RU IDs, 0 failures.
- [E8](E8-medical.md): five tasks measured; MIMIC 500 examples with F1-RadGraph 0.0803 in the med-env (every example fits the window — arms identical).
- [E9](E9-statistics.md): assembly, bootstrap, rejection and the threshold matrix are automated; the [error analysis](E-error-analysis.md) is written.
- [E10](E10-longqa.md): full runs on both languages and all windows; the main finding is that the hierarchy does not yet recover multihop QA evidence (a G1 hypothesis).

## Local checks, 2026-12-31

Python 3.12.3, `HF_HUB_OFFLINE=1 pytest -q -m 'not model'`: **594 passed**, 1 skipped, 6 deselected. The default coverage configuration excludes `evaluation/`. Live checks and mutation testing for the planned work are pending.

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

`ruff check src tests` passed. `mypy src/itersum tests/evaluation tests/test_api.py scripts/run_en_ladder.py scripts/run_ru_eval.py scripts/run_med_eval.py` passed (44 files). Repository-wide `mypy` reports 37 pre-existing errors in 7 files (build_fiction_corpus, the three f1_*_d22 scripts and three test files); `ruff format --check src tests` still flags a few files. The spaCy removal (F1-D22 cleanup, 2026-12-31) cut the debt from 123 errors in 30 files. Resolve the rest separately before claiming a clean full check.
