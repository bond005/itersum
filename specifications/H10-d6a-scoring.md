# H10-D6a. Scoring and statistics: implementation contract (milestone 3)

[Русский](H10-d6a-scoring_ru.md) · [Execution D5–D6](H10-execution.md) · [Data D2–D4](H10-corpus.md) · [Offline milestone 1](H10-d6a-offline.md) · [Stages milestone 2](H10-d6a-stages.md)

**Milestone contract.** Decomposition, module interfaces, edge cases and acceptance tests for the third H10-D6a step: the D5a scoring adapters (tokenizers, window/prefix matching, F1), the `run --stage score` stage writing `scores.parquet`, and the D5b statistics (preference accuracy, whole-component resampling with Bonferroni intervals, selection frequencies, simple controls). The semantic contract stays in [H10-execution.md](H10-execution.md) D5a/D5b and the table contracts in [H10-corpus.md](H10-corpus.md) D4a; this document records how the code is split and what the tests pin down. Milestone 3 remains provider-offline: only fake adapters run under the default suite, and `--live` has no operations for `score`/`select`. Real weights are exercised by `model`-marked tests that run locally on the GPU against the pinned revisions with `HF_HUB_OFFLINE=1`; they are excluded from the default suite.

## Scope and boundaries

In scope:

- D5a encoder adapters for the six pinned models: tokenization without specials, framing-special count, hidden states of one layer in FP32, full/window/prefix side plans, greedy P/R/F1 with zero-weight framing tokens and blocked maxima.
- The `score` stage: `pairs` + `texts` + `tasks` → `scores.parquet` with the D4a field contract, statuses `ok`/`overflow`/`excluded`/`failed` with reasons, `--resume`, encoding reuse and D5a token counting.
- D5b statistics: preference accuracy (pairwise 1/0.5/0, unique-best 1/k credit, within-task then across-task averaging, C per-anchor), Spearman with average ranks, Kendall τ-b, Pearson after subtracting task means; whole-component resampling (`default_rng(42)`, 10,000 draws, identical indices for paired differences), Bonferroni confirmatory intervals at percentiles 0.625/99.375 (`linear`) and exploratory 2.5/97.5, the >1% undefined-replicate rule; development selection on 2,000 cluster draws with family/layer frequencies; simple controls (length ratio, Jaccard, TF-IDF cosine).
- `select --bootstrap N` and the real D5a tokenizer factory used by `score`.

Out of scope for this milestone: `validate`, `freeze`, `test`, `export`, `verify` (milestone 4, implemented — see the [live contract](H10-d6a-live.md)); live provider adapters, the D4a register and the pilot (milestone 4); per-judge and leave-one-family-out selection panels are implemented as functions but the pilot/main manifests decide their use. The `generate`/`translate` stages kept the `tokenizer_id="chars"` placeholder in this milestone; milestone 4 replaced it with the providers' own chat-template counters, and `score` remains the only consumer of real D5a counting here.

Constraints: nothing here imports the `itersum` runtime (`core`, `scoring`) or assumes a summarization use case. `torch`, `transformers`, `numpy` and `sklearn` are imported lazily; the default offline suite never imports `torch`/`transformers` (fake adapters) and must pass without weights or network. The package reuses the reviewed `itersum.evaluation.gte` loaders and the `itersum.evaluation.windows` machinery for window/prefix planning and greedy matching.

## Dependencies

- New extra `h10 = ["numpy>=1.26", "scikit-learn>=1.4"]` in `pyproject.toml`; `torch`/`transformers` come through the existing extras. All imports stay lazy; a missing package raises with the extra named.
- All six model revisions stay pinned in `contracts.MODELS` (the D5a table). An offline test cross-checks them against `itersum/evaluation/gte.py` (`GTE_REVISION`, `BGE_REVISION`) and the `BASELINES` table of `scripts/h9_public_scores.py`; a drift is an integrity failure (exit 4) and blocks execution.
- Model tests run on the local RTX 3060 with the local HF cache and `HF_HUB_OFFLINE=1`; the report records hardware, driver and cache state.

## Modules

Work lives in `src/itersum/evaluation/h10/`, tests in `tests/evaluation/h10/`, the command stays `scripts/h10.py`.

| File | Input → output | Acceptance |
|---|---|---|
| `encoders.py` | Model key + optional device → encoder adapter | Declares `tokenize`, `specials`, `hidden_states`, `max_length`, `revision`, `layers`, `languages`; `hidden_states` returns FP32 NumPy rows converted once from the adapter tensor and records peak GPU bytes when measurable; `gte`/`bge` reuse `itersum.evaluation.gte` loaders, the legacy four load via `AutoModel`/`AutoTokenizer` with `trust_remote_code=False`; layer outside 1..N raises `InvalidConfigError`; revision drift from the D5a table raises `IntegrityError`; `FakeEncoder`/`FakeAdapterFactory` are deterministic per seed and never touch `torch` |
| `matching.py` | Texts, adapter, mode → plan + raw (p, r, f1) | `full`: one pass over the whole side, `content + specials > limit` is overflow (no window fallback); `window`: above 512 positions including specials, 510 content tokens with stride 460, overlap rows prefer the representation farther from the nearest edge with the earlier window on ties (as `windows.py::_dedup_provenance`); `prefix`: first 510 content tokens with framing specials; framing rows stay match targets with zero aggregation weight; L2-normalized FP32; the greedy matcher runs in pure NumPy (row/column maxima, blocked maxima) so the offline suite never imports `torch`; dense ≡ blocked; reversal swaps P and R; identical texts give F1 = 1; empty sides are rejected by the stage, never scored |
| `stages_score.py` | Manifest artifacts, adapter factory, clock → `scores.parquet`, `events.jsonl`, `exclusions` | Reads `ok` pairs only; per pair computes the `analysis.models` configs applicable to the pair language; the full D5a inventory is 180 union configs = 156 per eligible EN or RU pair (36 modern `full` + 36 `window` + 36 `prefix` + 48 legacy `window`); D4a field contract: key `(pair_id, model, revision, layer, mode)` plus `limit, n_ref, n_cand, windows_ref, windows_cand, p, r, f1, elapsed_ms, peak_bytes, status, reason`; statuses `ok`/`overflow`/`excluded`/`failed` with reasons; exclusions appended for every excluded/failed cell; `--resume` skips valid keys by hash; encoding reuse cache keyed by SHA-256 of chunk IDs per (revision, layer); token counts include framing specials per the applicable D5a tokenizer; float64, no rounding, no zero imputation |
| `accuracy.py` | Scores, labels, pairs/comparisons, tasks → accuracy aggregates | D5b.4 pairwise rules (correct 1, metric tie within 1e−12 → 0.5, reversal 0), unique-best 1/k credit, average within task then across tasks, C averaged within anchor first; Spearman with average ranks, Kendall τ-b, Pearson after subtracting task means for ratings and F1; excluded human-tie and `insufficient` shares; strata `easy`/`hard` (and `late` for C) reported separately |
| `resampling.py` | Group map + per-replicate statistic → intervals and selection frequencies | `np.random.default_rng(42)`; 10,000 draws with replacement of the observed group count retaining all rows and multiplicities; identical index draws for paired differences; Bonferroni intervals at 0.625/99.375 (`linear`) for H1/H2, exploratory 2.5/97.5 otherwise; more than 1% undefined replicates invalidate confirmatory intervals; 2,000 cluster draws of development selection → family and layer frequencies; full precision until display |
| `controls.py` | Texts + tasks → length ratio, Jaccard, TF-IDF cosine | Shorter-to-longer length ratio; Jaccard of casefolded `\w+` word sets; TF-IDF cosine via sklearn `TfidfVectorizer(lowercase, token_pattern=r"\w+", unigrams, smooth_idf=True, norm="l2")` with the vocabulary fit on unique development texts of that language (C adds titles and leads); zero variance or fewer than two groups give `undefined` with a reason; never select by edit type or sampling labels |
| `selection.py` (extended) | + panels per judge and leave-one-family-out selection | D5b.2: repeat selection with `labels.mistral`/`labels.glm` targets and excluding each generator family in turn; frozen costs reused; fixed-layer correlations recorded alongside the winner |
| `run.py`, `scripts/h10.py` (extended) | `run --stage score [--resume]`; `select --bootstrap N` | `score` dispatches through the shared stage machinery (events, exit codes, state hashes); a lazy `tokenizer_for(model_key)` factory supplies D5a counting; `--live` for `score` switches fake adapters to the real D5a encoders (local weights, offline HF cache, no network calls), `select` has no live operations and exits 2; `--bootstrap N` appends `selection_frequencies` to `selection.json` |

`matching.py` takes the pure planning helpers of `itersum.evaluation.windows` (`_chunk_spans`, `_dedup_provenance`, `_side_plan`, re-exposed as public `chunk_spans`/`dedup_provenance`/`side_plan` without behavior changes) and pairs them with a NumPy greedy matcher; adapter tensors are converted to FP32 NumPy rows once per chunk. The torch functions of `windows.py` stay byte-compatible and act as the H9 reference implementation; the model tests require the NumPy path to agree with them within 1e−4. Fake adapters return NumPy arrays.

## Stage contract: `score`

Input artifacts from the manifest: `pairs`, `texts`, `tasks` (and `split` for the completion counters). The stage:

1. Validates the D4a field contracts with the shared readers; unknown fields, duplicate keys or wrong types are invalid input (exit 2).
2. Plans cells: for every pair with `status="ok"` and every config of `analysis.models` applicable to the pair language, one cell `(pair_id, model, revision, layer, mode)`. Applicability: `mnli` EN only, `rosberta` RU only, the rest both languages. A pair with `status!="ok"`, a missing candidate/reference text, a wrong role or language, or an empty side excludes all its cells with the corresponding reason.
3. Computes per cell: token counts `n_ref`/`n_cand` including framing specials with the model's tokenizer; the mode plan (`windows_ref`/`windows_cand`); `full` cells with `content + specials > limit` on either side are `overflow` without any model call and without window fallback. `window`/`prefix` cells never overflow: `window` splits at 510/460, `prefix` truncates to 510 content tokens.
4. Reuses encodings: chunk vectors are cached by SHA-256 of `(revision, layer, precision, chunk_ids)`; window/prefix of one side share the first chunk; short sides share one encoding across all three modes.
5. Writes one `scores.parquet` row per cell: `p`, `r`, `f1` as float64 with full precision; `elapsed_ms` wall time of encode + match; `peak_bytes` measured additional GPU memory when measurable, else null; `status` and `reason`. Never caches or writes a score for an excluded/overflow cell and never imputes zero.
6. `--resume`: the per-stage state file records the manifest hash; valid existing cells (key + input hash match) are skipped, the rest recomputed; changing inputs without a new manifest revision exits 4. Parquet is written atomically (temp file + rename) via lazy `pyarrow`.
7. Events follow the D6a discipline (start, each completed item, ≥60 s heartbeat, exit) and the completion event records `rows_in = rows_ok + rows_excluded + rows_failed + rows_pending`. Pending items preclude completion.

Offline runs inject a deterministic `FakeAdapterFactory` (seed-stable IDs and vectors, zero cost); real runs inject the lazy adapters of `encoders.py`. The `analysis.models` list decides the config set; the pilot/main manifests list the full 180-config union, which yields the required 156 cells per eligible pair and language.

## D5b statistics contract

Semantics per [H10-execution.md D5b](H10-execution.md); the mapping to functions:

- D5b.1–3 (matrix, winners, frozen choices): existing `tables.py`/`selection.py`; milestone 3 adds the fixed-layer correlations to the `select` output and the panel variants of D5b.2.
- D5b.4 (preference accuracy): `accuracy.pairwise_accuracy` for A/B (within task, then across tasks) and `accuracy.comparison_accuracy` for C (within anchor, then across anchors). Human ties and `insufficient` leave denominators and are reported as shares. Example: ratings [0.9, 0.5, 0.5], F1 [0.8, 0.7, 0.6] → two correct pairs out of two → 1.0; unique-best credit 1/1.
- D5b.5 (controls): `controls.length_ratio`, `controls.word_jaccard`, `controls.tfidf_cosine`. The TF-IDF vocabulary fits on unique development texts of the language; an empty vocabulary or fewer than two distinct groups gives `undefined` with a reason.
- D5b.6 (resampling): `resampling.draw_indices` (10,000 group draws, `default_rng(42)`), `resampling.interval` (percentile choice by family), `resampling.undefined_share`, `resampling.selection_frequencies` (2,000 cluster draws). Paired differences must consume identical draw indices; never reselect on test. One component gives no interval.

## CLI

```bash
python scripts/h10.py run --manifest runs/H10/pilot/manifest.json --stage score --resume
python scripts/h10.py select --manifest runs/H10/main/manifest.json --language ru --task grounded_qa --bin long --bootstrap 2000
```

Exit codes unchanged: 0 success, 2 invalid input or permissions, 3 budget/external failure, 4 integrity failure, 5 no eligible choice. Default offline; `--live` on `score` uses the real local D5a encoders (offline HF cache, no network), `--live` on `select` exits 2 before any work.

## Edge cases

- Window spans for 510 content tokens: one span `[0,510)`. For 511: `[0,510)`, `[460,511)`; every position appears exactly once; overlap positions prefer the more central chunk with the earlier chunk winning ties. For 513: `[0,510)`, `[460,513)`.
- `full` at exactly `limit − specials` content tokens is `ok`; one more token is `overflow`. The boundary holds for 8191/8192/8193 content tokens against the 8192 limit (specials included) and 511/512/513 against 512.
- Asymmetric overflow: one side over the limit marks the cell `overflow`; the other side's length is still recorded.
- Duplicate overlap tokens (repeated IDs) are deduplicated by position, never by ID.
- Empty side (zero content tokens) excludes the pair cells before any model call; matching functions reject empty input.
- Identical texts give P = R = F1 = 1; swapping sides exchanges P and R.
- Two candidates with identical prefixes and different endings tie in `prefix`; their `full` and `window` plans must represent both endings.
- `mnli` never applies to RU, `rosberta` never to EN; the inventory per language is 156 cells.
- A tokenizer whose framing-special count differs from 2 recomputes the content budget (`512 − specials`) and records it; all six D5a tokenizers have exactly 2 specials (model test asserts this).
- `scores.parquet` values must be finite floats; NaN/Inf in `p`/`r`/`f1` is `failed` with reason `nonfinite` and flagged for investigation.
- Duplicate score keys or an incomplete matrix still block `select` (existing behavior, now exercised end-to-end from the `score` stage).
- Resampling: one component → no interval; more than 1% undefined replicates → confirmatory intervals invalid; exploratory labeling applies outside H1/H2.
- TF-IDF: identical development texts always reproduce the same vocabulary and cosine values; C includes titles and leads.

## Acceptance tests

Offline pytest tests under `tests/evaluation/h10/`, default markers, no network, no model weights, no `torch`/`transformers` imports; fake adapters and an injectable clock stand in for real models.

| Test module | Pins down |
|---|---|
| `test_matching.py` | span plans at 510/511/512/513 content tokens, provenance centrality and earlier-window tie rule, prefix truncation, `full` overflow boundary (limit−specials vs +1), P/R swap on reversal, identical texts F1 = 1, zero-weight framing tokens, dense ≡ blocked for any block size, empty-side rejection |
| `test_encoders.py` | adapter interface completeness on fakes; D5a revisions equal `gte.py` constants and `h9_public_scores.py` `BASELINES`; layer range validation; language applicability; lazy import errors naming the extra; `FakeEncoder` determinism |
| `test_stages_score.py` | `scores.parquet` D4a field contract; 156-cell inventory per language with the 180-config union; statuses and reasons (`pair_status`, `missing_text`, `empty_side`, `overflow`, `failed`); exclusions; `--resume` idempotence and hash verification; encoding reuse across modes; token counts including specials; atomic write; events `rows_in` equality |
| `test_accuracy.py` | D5b.4 pairwise rules, metric tie at 1e−12, unique-best 1/k credit, within-task then across-task averaging, C within-anchor averaging, Spearman average ranks, Kendall τ-b, task-mean-centered Pearson, excluded-tie and `insufficient` shares, strata |
| `test_resampling.py` | `default_rng(42)` determinism, whole-group draws with multiplicities, identical indices for paired differences, Bonferroni 0.625/99.375 (`linear`) vs exploratory 2.5/97.5, >1% undefined rule, one-component no-interval, 2,000-draw selection frequencies, full precision |
| `test_controls.py` | length ratio, word-set Jaccard, TF-IDF parameters and development-vocabulary fitting, `undefined` reasons, C titles/leads |
| `test_run.py` (extended) | `score` dispatch and state hashing, adapter factory injection, `--live` fail-closed for `score`, `select --bootstrap` wiring into `selection.json` |
| `test_selection.py` (extended) | fixed-layer correlations, per-judge panels, leave-one-family-out selection with frozen costs |

Model-marked tests (`pytest -m model`, run locally on the GPU with `HF_HUB_OFFLINE=1`, excluded from the default suite):

| Test module | Pins down |
|---|---|
| `test_d5a_models.py` | real weights: boundary 511/512/513 and 8191/8192/8193 including specials on either side, asymmetric overflow, duplicate overlap tokens, identical texts F1 ≈ 1, reversed order swaps P and R, dense ≡ blocked, short sides agree across `full`/`window`/`prefix` within 1e−4, H9 fixed layers vs the window implementation agree within 1e−4 on predefined RU/EN pairs, prefix tie with both endings represented in full plans, specials == 2 for all six tokenizers |

## Verification after implementation

Default pytest suite plus `-m 'not model'`, the model suite on the local GPU, `ruff check`, strict `mypy` on the new files, line coverage of `src/itersum/evaluation/h10` reported separately (≥85% on the new modules), and a scoped mutatest2 sample per the project rules with a survivor analysis.

## Status tracking

`reports/H10-d6a-scoring.md` and `reports/H10-d6a-scoring_ru.md` record the TDD cycle, coverage and mutation results. PLAN and the H10 status lines are updated in both languages after the milestone passes. The milestone 2 deviation note about the `chars` placeholder is superseded by milestone 4 ([live contract](H10-d6a-live.md)): live runs of `generate`/`translate` count with the providers' own chat-template tokenizers and key `texts.lengths` by model id; fakes keep `chars`. If the D4a register format changes while building the real register, H10-corpus.md D4a is amended in both languages before the change is used.
