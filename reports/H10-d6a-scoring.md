# H10-D6a. Scoring and statistics: implementation report (milestone 3)

[Русский](H10-d6a-scoring_ru.md) · [Milestone contract](../specifications/H10-d6a-scoring.md) · [Execution spec](../specifications/H10-execution.md) · [Offline milestone 1](H10-d6a-offline.md) · [Stages milestone 2](H10-d6a-stages.md)

**Milestone 3 of H10, offline plus local model checks.** The D5a scoring adapters (tokenizers, window/prefix plans, greedy F1), the `run --stage score` stage writing `scores.parquet`, and the D5b statistics (preference accuracy, whole-component resampling with Bonferroni intervals, selection frequencies, simple controls) are implemented under TDD and verified. Real weights are exercised by 36 `model`-marked tests run locally on an RTX 3060 with the offline HF cache; no network calls were made. `validate`/`freeze`/`test`/`export`/`verify`, live provider adapters, the D4a register and the pilot remain milestone 4.

## TDD cycle

1. Red: collection errors for `test_matching`/`test_encoders`/`test_stages_score`/`test_accuracy`/`test_resampling`/`test_controls` and the `select`/`selection` extensions — the modules did not exist yet.
2. Green: minimal implementations of `matching`, `encoders`, `stages_score`, `accuracy`, `resampling`, `controls`, the `selection`/`pipeline` extensions and the `run`/CLI wiring; the suite turned green stage by stage.
3. Defects found by the tests themselves and fixed along the way:
   - `plan_side` for `prefix`: the spans do not cover the tail of the side, and `windows.side_plan` iterates all positions — IndexError at position 510. The side is now truncated to the planned prefix before provenance/side assembly.
   - the fake encoder drew token vectors from one shared RNG, so vectors depended on first-encounter order and stage results disagreed with `match_pair` on identical inputs; vectors now come from a per-token RNG seeded by `(factory seed, token id)`.
   - two test expectations encoded wrong semantics: framing rows remain match *targets* (they absorb matches, they just do not aggregate), and the prefix tie requires sides longer than 510 tokens — the tests were corrected, not the code.
   - `run_score` received the adapter factory but `_score_cell` imported the real loader instead — offline runs silently ignored the injected fakes; the factory is now threaded through, with a per-model fail-fast cache for load errors.
   - reading existing `scores.parquet` rows looked models up by key instead of model ID (`MODEL_BY_ID`).
   - `LayerEncoder.special_token_count` was a method while `WindowedEncoder` exposes a property (`windows.windowed_gte_match` calls it without parentheses) — standardized on the property.
   - `EncoderHandle` passed `_build_windowed` without the handle argument — caught by the model tests on the first real load.

## Implemented

- `matching.py` — `full`/`window`/`prefix` spans (510 content tokens, stride 460, 512 cap including framing; `full` overflow without window fallback), side plans reusing the public `windows` planners (`chunk_spans`/`dedup_provenance`/`side_plan`, behavior unchanged), greedy P/R/F1 in pure NumPy with FP32 L2 normalization, zero-weight framing rows, dense ≡ blocked maxima, empty-side and overflow exceptions.
- `encoders.py` — `EncoderHandle`/`LayerEncoder` for the six pinned D5a models: `tokenize`, `specials`, `hidden_states` (FP32 NumPy, peak GPU bytes recorded), `max_length`, `revision`, `layers`, `languages`; `gte`/`bge` reuse the reviewed `itersum.evaluation.gte` loaders, the legacy four load via `AutoModel`/`AutoTokenizer` with `trust_remote_code=False`; lazy `load_tokenizer` for counting; deterministic `FakeAdapterFactory` for the offline suite.
- `stages_score.py` — the `score` stage: `pairs` × applicable configs → `scores.parquet` with the D4a field contract (`pair_id, model, revision, layer, mode, limit, n_ref, n_cand, windows_ref, windows_cand, p, r, f1, elapsed_ms, peak_bytes, status, reason`); statuses `ok`/`overflow`/`excluded`/`failed` with reasons; per-cell exclusions; encoding reuse by chunk hash per (model, layer); `--resume` via `score_inputs.json` (key + input hash); atomic parquet write; `rows_in = ok + excluded + failed + pending` completion events; `full_inventory()` returns the 180-config union (156 per language per pair).
- `accuracy.py` — D5b.4 pairwise preference accuracy (1/0.5/0, unique-best 1/k credit, within-task then across-task means, C within-anchor), Spearman with average ranks, Kendall τ-b, Pearson after subtracting task means, excluded tie/insufficient shares, strata.
- `resampling.py` — `default_rng(42)` group draws with replacement and multiplicities, identical indices for paired differences, Bonferroni confirmatory intervals (percentiles 0.625/99.375, `linear`) and exploratory 2.5/97.5, the >1% undefined-replicate rule, 2,000-draw selection frequencies.
- `controls.py` — length ratio, casefolded `\w+` word-set Jaccard, TF-IDF cosine via sklearn `TfidfVectorizer` (lowercase, `\w+`, unigrams, `smooth_idf=True`, L2, vocabulary fit on unique development texts), `grouped_means` with `undefined` reasons.
- `selection.py`/`tables.py`/`pipeline.py` — `select_winners_rows` with multiplicities, fixed-layer correlations, per-judge panels (`mistral`/`glm`), leave-one-family-out panels, `select --bootstrap N` selection frequencies.
- `run.py`/`scripts/h10.py` — `run --stage score` through the shared stage machinery; `--live` switches `score` to the real local D5a encoders (offline HF cache, no network); lazy `tokenizer_for(model_key)` counting content + specials.
- Tests: 489 offline tests under `tests/evaluation/h10/` (no network, no weights, no `torch`/`transformers` imports) plus 36 model tests (`test_d5a_models.py`).

## Quality gates

- Scoped offline suite `tests/evaluation/h10`: 489 passed. Default project suite plus `-m 'not model'`: 1,075 passed, 49 deselected. Model suite on the RTX 3060 with `HF_HUB_OFFLINE=1`: 36 passed (~12 s).
- `ruff check` on the h10 package, its tests, `scripts/h10.py` and `windows.py`: clean. Strict `mypy` scoped as in milestone 2 (`MYPYPATH=src mypy src/itersum/evaluation/h10 src/itersum/evaluation/windows.py scripts/h10.py`): clean (20 files).
- Line coverage of `src/itersum/evaluation/h10` measured separately: **92% lines, 90% branches** with the model tests included (525 tests) and **91%/90%** offline-only. New modules: `matching` 95%, `accuracy` 96%, `resampling` 97%, `controls` 98%, `selection` 98%, `pipeline` 99%, `stages_score` 89%, `encoders` 87% with model tests (63% offline-only — the real-adapter paths are model-tested by design). Command:

  ```bash
  .venv/bin/python -m pytest tests/evaluation/h10 \
    --cov-config=/tmp/opencode/h10.coveragerc \
    --cov=src/itersum/evaluation/h10 --cov-branch --cov-report=term-missing
  ```

- Model acceptance (D5a): all six tokenizers have exactly 2 framing specials; window spans at 510/511/512/513 content tokens are `[0,510)`, `[0,510),[460,511)`, `[0,510),[460,512)`, `[0,510),[460,513)`; `full` fits 8,190 and overflows at 8,191 content tokens against the 8,192 limit (specials included), asymmetrically on either side; duplicate overlap tokens keep every position exactly once; identical texts give F1 ≈ 1; reversal swaps P and R; dense ≡ blocked (≤1e−6); the NumPy path agrees with the torch reference `windows.windowed_gte_match` at the H9 fixed layers (gte/bge 12, mbert 9, xlmr 6, mnli 19, rosberta 20) within 1e−4 on predefined RU/EN pairs; short sides agree across `full`/`window`/`prefix` within 1e−4; two candidates sharing a 520-token prefix tie in `prefix` (F1 ≈ 1) while `window` and `full` distinguish the endings; peak GPU bytes are measured on CUDA.

## Mutation testing

mutatest2 4.0.1 in the disposable `/tmp/opencode/mutest2-venv` (Python 3.12.3; numpy and scikit-learn added for the new imports, pytest-timeout for the model-test marker). Control mutation (`a + b` → detected) passed. Sample: 25 locations from 2,248 potentials (1.11%), seed `20270101`, serial dispatch, scoped command `pytest -q tests/evaluation/h10` with `PYTHONPATH=src` (the wrapper's plain `pytest -q` cannot collect the other test trees in the disposable venv, so mutatest was invoked directly; `PYTHONPYCACHEPREFIX` isolates the mutant bytecode).

Final run: **56 trials, 47 DETECTED, 9 SURVIVED**, no errors or timeouts; sensitivity **47 / (47 + 0) = 100%** (all survivors proven equivalent). Raw report: `reports/mutatest2.ASILvKY5/mutatest2.rst`. Five test gaps found and closed, each confirmed DETECTED on the rerun:

- `selection.py:95` (`!=` → `<` in the latency tie-break): a candidate with higher latency but lower peak memory must not win — `test_tie_rule_higher_latency_never_wins`;
- `resampling.py:42` (`<=` → `==`/`<` on `n_draws`): the rejection message is pinned — `test_zero_draws_rejected`/`test_negative_draws_rejected`;
- `stages.py:2374` (`==` → `>=` on the two human choices): a third review must not define `human_choice` and a reversed disagreement `right, left` must not agree — `test_human_choice_ignores_third_review`, `test_human_choice_reversed_disagreement`.

Survivor analysis:

1. `logs.py:81:42` (`ensure_ascii=False` → `True`/`None`): the logs are consumed as JSON; escaped output round-trips to the same data. Equivalent.
2. `pipeline.py:157:89` (`strict=True` → `None`): the length guard above the `zip` already rejects mismatched lists. Equivalent.
3. `selection.py:31:4` (length check removed): `zip(strict=True)` still raises `ValueError` on mismatch. Equivalent.
4. `selection.py:41:54` (`strict=True` → `None`/`False`): redundant after the line-31 length check. Equivalent.
5. `selection.py:108:11` (`|` → `&`/`^` in `Mapping[...] | None`): annotations are not evaluated under `from __future__ import annotations`. Equivalent.
6. `stages.py:934:4` (`isinstance(sections, list)` always true): `sections` is a required array field in D4a; the defensive fallback is unreachable with `None` on the admissible domain. Equivalent.
7. `stages.py:1271:57` (`None` → `True`/`False` for `qid`): `qid` is only used in `is not None` and string membership; the mutation never changes the branch. Equivalent.
8. `stages.py:2034:20` (mask dedup always taken): each (pair, family, view) is masked once per run and resume skips finished items; the dedup is defensive. Equivalent.
9. `stages.py:2335:19` (`and` → `or` on the median guards): medians are `None` only for empty per-judge lists, unreachable for admitted B reviews. Equivalent.

## Deviations and environment notes

- `--live` for `score` means the real local D5a encoders (offline HF cache; network remains forbidden and `HF_HUB_OFFLINE=1` is set in the model tests). `select` has no live operations and `--live` exits 2. Recorded in the contract.
- The `generate`/`translate` stages keep `tokenizer_id="chars"` until live adapters render per chat template (milestone 4); `score` is the only consumer of real D5a counting in this milestone (agreed with the study lead on 2027-01-01).
- transformers 5.27.1 emits a third-party `FutureWarning` (`rope_scaling` deprecated) while loading the vendored GTE model config; it does not affect results.
- Two intermediate runs of the same mutatest sample disagreed on `selection.py:95` (reported as surviving, then detected by an identical rerun) — a pyc-loading quirk of the disposable environment. The mutations were verified by writing the mutant bytecode directly and rerunning the distinguishing test; the final run is stable and consistent. Recorded per the project mutation rules.
- The H9 fixed-layer cross-check compares the h10 NumPy path against the torch reference implementation on the same encoder and layer; published H9 dataset numbers were not re-derived (the D5a table revisions are pinned by an offline AST cross-check against `scripts/h9_public_scores.py` and the constants of `src/itersum/evaluation/gte.py`).

## Pending (milestone 4)

`validate`/`freeze`/`test`/`export`/`verify`; live provider adapters (Cascade vLLM, Z.AI, RouterAI, local GGUF); the D4a register, the ten-QID translator trial and the pilot; wiring the D5b intervals and preference accuracy into `test`/`results.json`; replacing the `chars` placeholder in `generate`/`translate` with the live tokenizers.

## Status tracking

PLAN and the H10 status lines are updated in both languages with this milestone, and the milestone 2 deviation note about the `chars` placeholder is amended accordingly. If the register format changes while building the real D4a register, H10-corpus.md D4a is amended in both languages before the change is used.
