# E5. lm-eval integration

[Русский](E5-lm-eval_ru.md) · [Plan](PLAN.md)

**Partial.** The generation adapter, postprocessing, the QMSum query extraction and the question-aware payload budget are implemented. Revision verification and loop lifecycle checks remain.

## E5-D1, E5-D2, E5-D5. Adapter

`scripts/run_lm_eval.py` loads the pinned harness (`65a25f43`) on demand and uses packaged `evaluation/tasks/` via `include_path`. Verify actual task and dataset revisions against [E1](E1-paired.md). Missing harness → `ImportError` with installation instructions. `ItersumLM(config, task_configs=None, model_name="itersum")` supports `generate_until` only (`world_size=1`); both likelihood methods raise `NotImplementedError`.

Use per-task config and greedy generation (N=1, temperature 0, trace off). Record effective decoding, flag incompatible task settings before launch. Honor `max_gen_toks` or configured cap if absent; reject caps below the config floor. Cut at the earliest `until` match. Preserve request order. On document failure log the ID and return an empty prediction. `postprocess_samples` counts missing predictions or references per task and adds [E2](E2-metrics.md) `ours.*` separately from native results.

## E5-D6. Question and budget

For `longbench_qmsum` extract the query separately from the transcript before any truncation. Use a registered parser or task YAML. Supply the same question to [E1](E1-paired.md) and [E10](E10-longqa.md) via `question`; include it in the system message at every level and final pass. Use the effective question (call argument, otherwise configuration) when computing `usable` for both arms. Count the full rendered prompt before each send (I1). Share clients and tokenizers within a loop; release resources at loop shutdown.

## Acceptance

- A query after a long transcript survives in both arms and all folds. With no question, default prompts are unchanged. Remaining payload 511 → reject before sending; 512/513 → valid under A2.
- `max_gen_toks=128` → reserve 128. `aSTOPbEND` with `[END, STOP]` → `a`. One failed request leaves adjacent predictions and native metric keys intact. Repeated loops retain no closed loops or clients.
