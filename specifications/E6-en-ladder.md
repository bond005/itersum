# E6: English length ladder on lm-eval

[Русский](E6-en-ladder_ru.md) · PLAN row E6 · Spec v1.4: §9.1 (table 10)

Goal: run the EN evaluation ladder — `cnn_dailymail`; `longbench_gov_report`, `longbench_multi_news`, `longbench_qmsum`; `infinitebench_longbook_sum_en` — with 50 documents per tier and the entire ultra-long split, all revisions pinned and recorded. **`scrolls_govreport` is excluded** (decided 2026-12-24, recorded in PLAN): `tau/scrolls` is a script-only dataset that modern `datasets` (≥3.0) no longer loads, the datasets-server hosts no parquet export, and its role is a duplicate cross-check of the same government reports already evaluated via `longbench_gov_report`; the §9.2 thresholds use longbench_gov_report only. A converted jsonl mirror exists locally for an optional future cross-check.

## Dependencies

E5 (`ItersumLM`, include-pack, runner), E2 (metrics), §9.1 pitfalls (split names, metric heterogeneity, generation budgets).

## Decisions (E6-D1)

- **Tiers and allocation.** Base: `cnn_dailymail` — 50 docs. Medium: 50 docs across the three longbench tasks — 20 gov_report, 15 multi_news, 15 qmsum (gov_report is the E9 anchor task). Long: `infinitebench_longbook_sum_en` — 50 sampled docs, evaluated under the include-pack patch name `longbook_sum_eng` (the correct HF split; the builtin name carries the split mismatch of §9.1). Ultra: the *entire* `longbook_sum_eng` split (no sampling), run via `--include-ultra` and written to a distinct artifact directory (`<task>-ultra`). `scrolls_govreport` stays excluded (see goal); the first implementation still carried it in the allocation — removed 2026-12-24 when the run crashed on the script-only dataset. The allocation table is printed into the report (PLAN acceptance).
- **Sampling.** Fixed seed 42; docs are ordered by the task's canonical index and sampled deterministically (first k after a seeded shuffle, or by index — whichever the harness exposes; recorded). The same IDs are reused by both E1 arms and reruns.
- **Revisions.** Every dataset is pinned by exact HF revision in `data/ladder_config.json` at the first successful download; until then the loader refuses to run unpinned and asks for the revision. Reports print dataset name, revision and split. The InfiniteBench split mismatch (§9.1) and the loading incompatibility (deviation recorded 2026-12-24): the pinned revision is a script-only dataset that datasets ≥ 3.0 cannot build (no parquet export on the datasets-server), and the pip-installed lm-eval lacks include-pack support, so the tier runs a **standalone local task** (`longbook_sum_eng.yaml`, parquet builder) over the raw `longbook_sum_eng.jsonl` downloaded from the pinned commit and converted locally (`scripts/prepare_longbook_data.py`); provenance, commit and both sha256 hashes are recorded in `data/ladder-data/infinitebench/meta.json`. The loader asserts the local task loads and fails loudly otherwise.
- **Generation budgets.** Each task's `max_gen_toks` (512 / 1200 / 128 per §9.1) flows into `max_completion_tokens` via E5; the final summary must fit the task's budget — a per-task check warns when a generated summary equals the cap (possible truncation).
- **Runner.** `scripts/run_en_ladder.py`: per task → `lm_eval.simple_evaluate` with `ItersumLM` + the local tasks directory on the include path, native results saved verbatim, then E2 postprocessing (`ours.*`); per-task JSON plus a Markdown summary.
- **Offline tests.** The loader is unit-tested with fakes: split assertion, seed determinism, allocation table correctness, and the failure when a revision is missing.

## Acceptance (PLAN E6)

Record the allocation of the 50 examples across tasks. Check the split name against the pinned InfiniteBench revision; use the local YAML with `longbook_sum_eng` if needed.
