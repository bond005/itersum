# H9. GTE BERTScore for Russian and English — stage report

[Русский](H9-gte-bertscore_ru.md) · [Spec](specifications/H9-gte-bertscore.md) · [E2](specifications/E2-metrics.md) · [E3](specifications/E3-windows.md) · [E4](specifications/E4-ru-rescale.md) · [Plan](specifications/PLAN.md)

**Selection results (2026-12-31).** 1 210 pairs labelled (1 082 ok, $2.55 total): primary-group (513–8 192) Pearson with H_GLM per language — RU: legacy 0.088, GTE-512 L2 0.232, GTE-8192 L2 0.212; EN: legacy −0.206, GTE-512 L12 0.090, GTE-8192 L1 −0.016. **Layer frozen: L1** (common layer by the H9-D3 criterion — maximum mean primary-group Pearson across languages: RU 0.208, EN −0.016, mean 0.096), recorded before the holdout evaluation. Truncation-missing rate 0.7% (9/1 210, all with reasons); the designed `empty`/short-reference cases account for the rest of the missing labels. Holdout evaluation follows with the frozen layer.

## H9-D1. Protocol freeze (pilot scope)

1. **Triples.** RU: `IlyaGusev/gazeta` (MIT), indices 19, 21, 44, 53 of the E7-D1 frozen sample (`data/gazeta_sample.jsonl`). EN: `alexfabbri/multi_news` (license “other”, research use only), test-split lines 1, 7, 23, 41 fetched by ranged HTTP. Texts are sent to the judge for inference only; nothing is redistributed. Hashes: SHA-256 of D, C, R per row in `data/h9-pilot/pairs.jsonl`; manifest in `pairs.meta.json`.
2. **Candidates** (10 systems per document, deterministic seed 42, no model-generated text): `r` (reference), `lead510`, `rand3`, `drop_fact`, `swap_name`, `swap_number`, `negate`, `tail_swap`, `fabricated` (another document’s reference), `empty`. H9-D3 checks paraphrases, omissions, name/number substitutions, negation and tail changes.
3. **Splits.** The pilot is open by definition: it calibrates variability and cost and does not consume selection/calibration/holdout documents. E6/E7 are reserved for a transfer check on saved predictions. A layer is frozen only after the full selection set is labelled; the holdout stays sealed until then.
4. **Lengths.** Both tokenizers measure both sides with special tokens, no truncation. Buckets by the maximum GTE side: ≤512, 513–8 192, >8 192. Primary group for selection: 513–8 192.

### H9-D1a. Automatic labels (GLM-5.3-Flash)

- Ragas `0.4.4` (extra `itersum[h9]`), prompts and JSON schemas imported from `ragas.metrics._summarization` / `_factual_correctness` and rendered with `to_string`; parsing repeats Ragas `extract_json` + pydantic schema. S: `SummarizationScore`, `reference_contexts=[D]`, `response=C`, `coeff=0` (no conciseness bonus). F: `FactualCorrectness`, `response=C`, `reference=D`, `mode="precision"`, `atomicity="low"`, `coverage="low"` (frozen after the pilot per H9-D1a). Judge instructions are the Ragas English prompts for both languages — recorded as a pilot decision; RU-language variants remain open.
- Target `H = 2·S·F/(S+F)` when `S+F > 0`, else 0 for two valid zeros. Vectors verified: `(1,1)→1`, `(0,0)→0`, `(0,1)→0`, `(0.5,1)→2/3`. Missing labels carry reasons (no questions, no verifiable claims, judge failure, truncation, NaN, out of [0,1]).
- Judge settings: endpoint `https://api.z.ai/api/paas/v4/`, model `glm-5.3-flash`, thinking enabled (forced for GLM-5.3-Flash, cannot be disabled), `reasoning_effort="low"` (frozen after the parity check), `temperature=0`, `max_tokens=8192`, up to 3 attempts with jittered backoff; truncation is never retried. The claim-decomposition step gets a separate budget (`claim_max_tokens=16384`): pilot truncations at 4096 (reasoning shares `max_tokens` with the answer). Per-attempt usage recorded in `accounting-*.jsonl`; texts, keys and reasoning never logged. Question sets are frozen per document and cached; labels are cached only after full validation, keyed by judge, inputs and settings (identity hash excludes the API key).
- Effort parity: relabelled 18 pairs at `low` vs the pilot's `high` — correlations S/F/H = 0.983/0.970/0.976, mean |ΔH| = 0.058, 84.7% within-document pairwise ordering agreement; `low` roughly halves completion (reasoning) tokens. `low` is frozen for the selection run.
- Cost rates recorded 2026-12-31: input $0.15, cached input $0.03, output $0.50 per 1M tokens.
- Resumption is tested offline with a mock API (no repayment for saved labels) and observed live across interrupted runs.

### H9-D1b. Independent validation on Cascade — running

`mistralai/Mistral-Small-4-119B-2603` (Apache-2.0) is present at `/storage2/bi/models/`, the neighbour project’s `venv-judge` provides vLLM 0.28 with the native mistral loader. The judge is served **inside the running allocation 140648** on ngpu09 (GPUs 1,3, TP=2, port 18212, `max-model-len 32768`; the node has 10 × A100 and GPUs 1,3 were free; RAM 862 GB free). The service lifetime is bounded by the host job — an `sbatch` variant (`scripts/h9_mistral_launch.sh`) is ready for a standalone run. The probe (`scripts/h9_mistral_probe.py`) verified the endpoint, the served model identity and a full Ragas-compatible label on one pilot pair (5 calls, all parsed; `reasoning_effort="none"` per the Mistral template). Holdout labelling with Mistral starts only after the layer freeze (H9-D1b).

## H9-D2. Encoder and computation — implemented and verified

- Model `Alibaba-NLP/gte-multilingual-base`, revision `9bbca17d9273fd0d03d5725c7a4b0f6b45142062` (verified against the HF repo SHA), Apache-2.0. `config.json` pins `max_position_embeddings=8192`; the tokenizer advertises 32768 — the adapter caps at the model limit (tested).
- Vendored `new-impl` code (Apache-2.0, revision `40ced75c3017eb27626c9d4ea981bde21a2662f4`, upstream SHA-256 recorded) in `src/itersum/evaluation/vendor/new_impl/`; `trust_remote_code` is never used. One documented patch: `NewPreTrainedModel.get_extended_attention_mask` (removed from transformers ≥5; encoder-side 4.x equivalent). The load also repairs non-persistent buffers (`position_ids`, RoPE caches) that transformers 5.x fast-init leaves uninitialized — verified by a real-model test.
- `evaluation/gte.py`: lazy `[eval]` adapter. `encode(texts) → (ids, masks, vectors)` per content token in original order, eval mode, no gradients, no pooling; `encode_ids` for prepared window ids; layer numbering 0 = embedding output, 1..12 = blocks (tested on the real model).
- `evaluation/windows.py`: `windowed_gte_match(candidate, reference, encoder, limit, overlap)` — content budget `limit − special_tokens`, a fitting side is encoded in one pass, windows cover the tail with every position exactly once, CLS/SEP carry zero weight (E3 rules), blockwise maxima keep global row/column maxima (`_greedy_f1(..., block_rows=...)`), raw P/R/F1 retained. No silent truncation.
- `evaluation/metrics.py`: `BertsConfig(encoder="gte", revision, max_tokens, overlap, precision)`; GTE requires an explicit `num_layers` (0 is valid); rescale requires an explicit `baseline_path` (E4 constants are not transferred). Overflow with `windowed=False` raises `InvalidConfigError` with both lengths and the limit. Cache identity includes language, model, revisions, layer, precision, weighting, limit, overlap, assembly and matching rules, implementation version and rescale settings with the baseline file hash; the tag `bertscore-gte:1` is separate from E2/E3. Legacy hashes are unchanged (pinned by tests: RU `19a82b19…`, EN `e30ee39d…`).
- TDD evidence: 512/513 and 8192/8193 boundaries with special tokens on either side, asymmetric pairs, empty sides, batch padding, tail retention, blockwise-vs-dense equivalence, cache invalidation per field, legacy E3 re-run — offline with a synthetic encoder; on the real model: agreement with independent direct FP32 hidden-state scoring within `1e-4`, identical non-empty F1 ≈ 1, no truncation above the limit. Coverage (offline suite): `gte.py` 88%, `windows.py` 88%, `metrics.py` 90%; the remaining `gte.py` lines (real load path) are covered by `model` tests.

## H9-D3. Layer selection and context effects — pilot measurements

Pilot data: 8 documents (RU Gazeta indices 19/21/44/53, EN Multi-News lines 1/7/23/41) × 11 candidates = 88 pairs. Labels: 73 `ok`, 15 `missing` (9 × “no verifiable claims” — the designed `empty`/`drop_fact` cases; 6 × judge truncation on the longest candidates: `lead510`×1, `lead8190`×5). Missing rate by length: 0% for pairs ≤512, 40% (6/15) for the long extractives — the bottleneck is claim decomposition of long candidates at `max_tokens=4096`. **Protocol adjustment for the full run:** raise the claim-decomposition budget (e.g. 8192) while keeping S/NLI at 4096; record per-step limits.

Length shares by maximum GTE side (tokens incl. specials): RU 36/8/0, EN 36/8/0 for ≤512 / 513–8 192 / >8 192. The pilot documents do not reach 8 192 tokens, so the >8 192 bucket has no pilot pairs; the windowed path itself is covered by model tests (8 200 tokens, no truncation).

Correlation of raw F1 with H_GLM (Pearson; pilot, n=35 RU / 38 EN over all pairs — between-document variation dominates, so within-document rankings are reported separately):

| Series | RU r | EN r |
|---|---|---|
| legacy (RoSBERTa L20 / RoBERTa-MNLI L19) | −0.277 | +0.163 |
| gte-512, best layer | +0.634 (L12) | +0.306 (L12) |
| gte-8192, best layer | +0.634 (L12) | +0.270 (L11) |

Short pairs (≤512, n=31–32): RU legacy 0.474 → GTE-512 0.634 (L12); EN legacy 0.622 → GTE 0.62 (L0–L2), gte-512 = gte-8192 (by construction, no windows needed). **No short-pair regression observed.**

Primary group (513–8 192): only 4–6 pairs per language — far too small to select a layer or claim a long-context benefit (H9-D1: defer optimality claims). EN hints (legacy 0.640, GTE-512 up to 0.780 at L2, GTE-8192 L12 drops to 0.221) are noise at this n.

Within-document Pearson (mean over documents, ≥3 candidates): EN legacy 0.215 → GTE 0.31–0.36 (best L11/L12 at 512, L11 at 8192); RU legacy −0.28, GTE −0.15…−0.69. The RU negative association is a pilot finding worth recording: lexical F1 and the judge disagree within RU documents, plausibly because the perturbation candidates (`swap_number`, `negate`, `tail_swap`) keep near-1 F1 while losing judge points — exactly the failure modes BERTScore cannot catch (H9-D3). Whether this holds for real system outputs needs the full selection set.

Relabel variability (16 pairs, same settings): mean |ΔS| = 0.005, |ΔF| = 0.049, |ΔH| = 0.006 — the judge is stable; variability is dominated by documents, not by the judge. Power bootstrap on the primary group is degenerate at n=4–6 documents (95% intervals reach the ±2 bounds of a correlation difference), so the required document count cannot be set from the pilot — it is a gate for the full selection run.

Layer freeze: **not performed**. Selection data must be labelled first; the pilot layer sweeps serve only as sanity checks of the pipeline.

## H9-D4. Acceptance and decision — criteria frozen before the holdout

Prespecified (2026-12-31, before any holdout evaluation):

- **Useful effect (primary group 513–8 192):** the lower bound of the 95% paired bootstrap interval of the correlation difference (GTE-8192 at the chosen layer minus legacy) must exceed **+0.05**; the interval resamples documents with all their pairs (E9-style), 2 000 replicates, seed 42.
- **Short-pair noninferiority (≤512):** GTE-8192 Pearson must not be worse than legacy by more than **0.05** per language (bootstrap lower bound of the difference ≥ −0.05).
- **Long-context claim:** requires a separate comparison against GTE-512 on the primary group (lower bound > +0.05) — the GTE-8192 vs legacy gain alone does not establish a long-context benefit.
- **Judges:** replacement is recommended per language only when both judges (GLM and Mistral) confirm the gain; Mistral never revises layers, prompts or thresholds.
- **Resources:** warm time per pair ≤ 5 s (CPU, batch 1), peak encoder memory ≤ 8 GB, no silent context shrinking on OOM (failures are recorded as such). Logs flush per phase.
- **Cost limits:** holdout labelling ≈ $0.6–0.8 per judge at the measured $0.0014/pair.

Gates still open: selection labelling (running), layer freeze (from selection data), holdout labelling (GLM + Mistral), the acceptance comparison itself, and the final bilingual report update.

## Commands

```bash
# выборка подбора (1210 пар: 50 Gazeta + 60 Multi-News)
python scripts/h9_build_selection.py
# запечатывание контрольной (40 документов; до фиксации слоя)
python scripts/h9_seal_holdout.py
python scripts/h9_build_holdout.py
# разметка выборки: 6 воркеров, low-ризонинг, бюджеты 8192/16384
for i in 0 1 2 3 4 5; do
  ZAI_API_KEY=... python scripts/h9_label.py \
    --pairs data/h9-selection/pairs.jsonl --workdir reports/h9-selection \
    --judge glm-sel --effort low --max-tokens 8192 --claim-max-tokens 16384 \
    --workers 6 --worker-index $i &
done
# анализ выборки: длины, свип слоёв (один проход), выбор слоя
python scripts/h9_analyze_pilot.py --pairs data/h9-selection/pairs.jsonl \
    --workdir reports/h9-selection --judge glm-sel
# оценка числа документов (основная группа)
python scripts/h9_power.py --workdir reports/h9-pilot
# после фиксации слоя: разметка контрольной GLM и Mistral (vLLM на 18212)
python scripts/h9_label.py --pairs data/h9-holdout/pairs.jsonl \
    --workdir reports/h9-holdout --judge glm-holdout --effort low \
    --max-tokens 8192 --claim-max-tokens 16384
python scripts/h9_label.py --pairs data/h9-holdout/pairs.jsonl \
    --workdir reports/h9-holdout --judge mistral --endpoint http://127.0.0.1:18212/v1 \
    --model mistral-small-4 --effort none --no-thinking --max-tokens 8192 \
    --claim-max-tokens 16384
# анализ контрольной (по судьям) и приёмка
python scripts/h9_analyze_pilot.py --pairs data/h9-holdout/pairs.jsonl \
    --workdir reports/h9-holdout --judge glm-holdout
python scripts/h9_analyze_pilot.py --pairs data/h9-holdout/pairs.jsonl \
    --workdir reports/h9-holdout --judge mistral
```

## Results

- Labelling: 88 pairs, 73 ok / 15 missing with reasons; GLM cost ≈ $0.19 total (main $0.150, relabel $0.035, smoke $0.003); zero unclassified errors; resumption verified across three interrupted runs.
- Encoder verified: direct FP32 hidden-state agreement ≤ 1e-4; identical non-empty F1 ≈ 1; no silent truncation; legacy E3 re-checked.
- Judge is stable (|ΔH| ≈ 0.006); short pairs show no GTE regression; primary group too small to select a layer — the decision is deferred to the full selection set.
- `reports/h9-pilot/` holds labels, accounting, per-pair scores and the analysis JSON/rows.
