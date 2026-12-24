# E5: lm-evaluation-harness integration (`ItersumLM` + include-pack)

[Русский](E5-lm-eval_ru.md) · PLAN row E5 · Spec v1.4: §7.6 (function 5), §9.1 (table 10), §8 (harness revision pinning)

Goal: `evaluation/lm_eval_backend.py` provides `ItersumLM` — an adapter of `IterativeSummarizer` to the lm-evaluation-harness LM interface — plus an include-pack of task YAMLs under `src/itersum/evaluation/tasks/`, and `scripts/run_lm_eval.py` runs the harness and postprocesses our metrics alongside the native ones.

## Dependencies

B1 (`summarize_async`), C (hierarchy), E2 (`compute_metrics`); §7.6's inventory of harness metric inconsistencies; the pinned harness revision (recorded below once verified).

## Decisions (E5-D1)

- **Adapter.** `ItersumLM(LM)` with constructor `ItersumLM(config, task_configs=None, model_name="itersum")`. It implements only `generate_until`; `loglikelihood` and `loglikelihood_rolling` raise `NotImplementedError` (generation-only evaluation). `world_size` is 1.
- **Greedy decoding.** Every harness run overrides the generation settings regardless of `config`: `n_candidates = n_candidates_final = 1`, `sampling_temperatures = (0.0,)` (the harness's greedy convention), `trace=False`. `max_completion_tokens` is taken from the task's `max_gen_toks`; `until` sequences are applied by post-truncating the generated text at the first occurrence of any sequence (deterministic; the OpenAI-compatible client path does not expose server-side stop strings). `max_gen_toks < 64` fails config validation (the config floor, B1) — harness tasks on the ladder all pass ≥ 128.
- **QMSum query.** The query reaches the summarizer through the task's `doc_to_text`: the *native* `longbench_qmsum` task of the pinned harness already renders it (`Query: {{question}}` — the dataset field is `question`, not `input`), so no include-pack override is needed; `ItersumLM` stays generic and never special-cases a task.
- **Include-pack.** `src/itersum/evaluation/tasks/` holds only overrides, so native harness tasks are used untouched: `infinitebench_longbook_sum_en.yaml` patches `test_split: longbook_sum_eng` (upstream main currently says `longbook_sum_en` while the HF split is `longbook_sum_eng`; the same patch is prepared as an upstream PR — optional stage-5 item). QMSum needs no override (the native task already renders the query). The pack is installed with the wheel (`[tool.hatch.build.targets.wheel.force-include]`) and referenced via the harness's `include_path`.
- **Harness revision.** lm-evaluation-harness is *not* a dependency of itersum; `ItersumLM` imports it lazily and an absent package raises an `ImportError` with the pinned install line. The exact revision (main, `65a25f43` per §7.6) is re-verified and recorded here at the first successful run; `scripts/run_lm_eval.py` prints it into every report.
- **Metric postprocessing — deviation from §7.6 (5).** The PDF assigns ROUGE/BERTScore to `ItersumLM`'s usage stats, but the harness LM interface never receives references (and, per §7.6's own inventory, ROUGE/BERTScore are absent from the core metric registry — each task ships its own implementation). The reliable integration point is therefore postprocessing: `scripts/run_lm_eval.py` calls `lm_eval.simple_evaluate`, saves the native results untouched, then runs E2's `compute_metrics` over (prediction, reference) pairs per task and stores the numbers under a separate namespace (`ours.*`) — never averaged with the task-native ROUGE implementations (py-rouge vs rouge_score vs SCROLLS scripts differ; PLAN E9 computes longbench_gov_report ROUGE-2 separately from its native ROUGE-L). Recorded in PLAN.md as a resolved deviation.
- **File layout.** `evaluation/lm_eval_backend.py` (adapter), `evaluation/tasks/` (YAML pack), `scripts/run_lm_eval.py` (runner + postprocessing).

## Testable examples (offline)

1. Override logic: a base config with N=3/5 and temperatures (0.3, 0.7, 1.0) → the effective config used by `generate_until` has N=1, temperature 0.0, and `max_completion_tokens == max_gen_toks` (spy on the fake client records the single request per context).
2. `until` truncation: generated text containing "STOP" → truncated at the first occurrence; no sequence present → unchanged; multiple sequences → the earliest hit wins.
3. `loglikelihood`/`loglikelihood_rolling` → `NotImplementedError`.
4. Import guard: `find_spec("lm_eval")` stubbed to `None` → the guarded loader raises `ImportError` naming the pinned harness (the runner calls it before `simple_evaluate`). A failed document (e.g., `AllCandidatesRejectedError` from a truncated summary) is contained per context: `generate_until` logs it and returns an empty prediction, which `postprocess_samples` counts as skipped — one bad document never kills the run.
5. QMSum rendering: the include-pack `doc_to_text` on a sample row prepends the query before the transcript; the fake summarizer receives a context starting with the query.
6. Postprocessing namespace: scripted native results + scripted E2 metrics → the merged record keeps native keys untouched and adds `ours.rouge-2.f1` etc. without averaging.

## Acceptance (PLAN E5)

Test stopping (`until`) and length (`max_gen_toks`) on a small sample. Preserve native task metrics alongside E2. Never average incompatible ROUGE implementations.
