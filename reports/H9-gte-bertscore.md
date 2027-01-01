# H9. GTE BERTScore for Russian and English — stage report

[Русский](H9-gte-bertscore_ru.md) · [Spec](specifications/H9-gte-bertscore.md) · [E2](specifications/E2-metrics.md) · [E3](specifications/E3-windows.md) · [E4](specifications/E4-ru-rescale.md) · [Plan](specifications/PLAN.md)

## H9-D5.1. Public release v3.0

The [card](https://huggingface.co/datasets/bond005/bertscore-text-pairs/tree/v3.0) reports six tasks. We checked 213,840 F1 values. We replaced long-pair labels, moved 24 previous questions per language to selection and reserved 32 new ones for holdout. Correlations are not directly comparable across releases. On one long pair per language, F1 differed from `chunked_bertscore` by less than 0.000001 for RoBERTa-MNLI L19 and RoSBERTa L20.

All three prompts agreed exactly on 113/336 pairs for Mistral and 86/336 for GLM. Ranges of at least three points occurred on 115 and 13 respectively. Both judges preferred rewrites to shortened answers and swapped endings on 64/64 holdout groups. This tests sensitivity to synthetic edits. The GLM API reported 1,008 requests, 2,227,357 input tokens (640 cached) and 76,897 output tokens. A JSON parsing failure in the initial Mistral pilot led to structured output for all Mistral ratings. Selecting with either judge separately picks GTE L8 for English. For Russian, Mistral picks RoSBERTa L24 and GLM picks GTE L8.

| Model | Pearson (quality) | Mistral | GLM |
|---|---:|---:|---:|
| EN GTE L8 | .9341 | .8900 | .9068 |
| EN MNLI L19 | .8611 | .8388 | .8164 |
| EN BGE-M3 L1 | .8680 | .8298 | .8397 |
| RU RoSBERTa L24 | .9244 | .8799 | .8970 |
| RU RoSBERTa L20 | .8789 | .8349 | .8547 |
| RU GTE L1 | .9257 | .8762 | .9036 |
| RU BGE-M3 L24 | .8681 | .8356 | .8322 |

Paired 95% Pearson difference intervals (2,000 resamples, `default_rng(42)`, 16 blocks of two linked questions per language). GTE L8 minus MNLI L19: [0.0384, 0.1076]; minus XLM-R L1: [0.0271, 0.0812]. GTE L1 minus RoSBERTa L24: [−0.0105, 0.0131]. Full context minus 512 at the same GTE layer: EN [0.0199, 0.0569], RU [0.00001, 0.00082]. Intervals are descriptive, unadjusted for multiple comparisons.

## H9-D5. Version v2.0: task-specific selection

Verified 1,590 pairs and 114,480 F1 scores. MTRAGEval B uses 93 MTRAG tasks (46 conversations) and 48 MTRAG-UN holdout tasks. IBM revision `e0970de1b1207c2a9506adf238e6e1a22037e38a`. The 45 edited examples in `llm-training` lacked IDs. We recovered 93 machine translations from `meno_stand/data/fewshots/source`: 89 matched by document IDs and history length and four ambiguous refusals by question and answer. Qwen3-8B translated holdout. Qwen3-8B and Mistral-Small-4 ran on Cascade. Meno-Lite 0.1 IQ3_M and Gemma 4 E4B-it Q3_K_M ran on RTX 3060 with llama.cpp b13880. The judge did not see generator names, histories or passages. No new GLM calls were made.

### How the choice varies by task

Each entry gives the layer and window limit selected for that encoder on `selection`, followed by Pearson correlation on `holdout`. Both limits give identical scores for short sentences. Most MTRAGEval answers also fit in one short window, so small differences between limits there say little about long-context performance.

| Config | GTE: layer / limit → r | BGE-M3: layer / limit → r |
| --- | --- | --- |
| `en` | 7 / 512 → 0.907 | 24 / 512 → 0.910 |
| `ru` | 11 / 512 → 0.788 | 24 / 512 → 0.799 |
| `en_long` | 8 / 512 → 0.516 | 24 / 512 → 0.694 |
| `ru_long` | 1 / 8192 → 0.449 | 24 / 512 → 0.576 |
| `en_mtrag` | 4 / 512 → 0.726 | 2 / 512 → 0.654 |
| `ru_mtrag` | 7 / 512 → 0.723 | 23 / 8192 → 0.654 |

On Russian MTRAGEval, selection favored BGE-M3 (0.8088 vs 0.8075 for GTE). The order reversed on holdout. We retained the original selection. Small differences on a development sample can be unstable.

We also tested whether the metric chose the same answer as the judge. Of 48 holdout questions per language, Mistral identified a unique winner for 29 English and 20 Russian questions. GTE agreed on 23/29 and 18/20 respectively; BGE-M3 agreed on 20/29 and 17/20. We exclude judge ties and award 1/k credit if the judge's winner is among k tied metric winners.
## H9-D5. Long-answer methodology audit (local pilot before GLM)

[Zhang et al., §§3–4, Appendix B, Figure 3](https://openreview.net/forum?id=SkeHuCVFDr) select a layer using Pearson correlation of F1 with segment-level human ratings on WMT16, separate from WMT18 evaluation. Hits@1 evaluates selection of a generation system. [Bruches, Baturova and Bondarenko, §§5–7, Table 6](https://doi.org/10.15514/ISPRAS-2025-37%283%29-10) cross-evaluate GigaChat and YandexGPT outputs with three prompts on a 1–5 scale. The average leaders ByT5-base L8 and ByT5-large L29 (both 0.442) apply to those tasks and cannot establish the optimum for long answers.

Local pilot: 48 questions, 144 pairs, 616–1387 tokens per side. Among 72 configurations BGE-M3 L24 with 512-token windows won on selection. Holdout Pearson correlation with initial Mistral labels: EN 0.694 vs 0.674 at 8192, RU 0.576 vs 0.550. These are exploratory results. The holdout has been inspected. Six of 48 swapped endings and 34 of 48 shortened answers received maximum ratings. In `long-en08` a weather answer switches to photograph preservation. The rendered prompt includes the ending.

Follow-up on 72 selection pairs only: changing the instruction, requesting both ending quotes and penalizing unrelated material explicitly ranked all 24 rewrites above swaps. Nine responses failed at least one exact quote check against the last 650 characters. Several changes were made together, so the cause cannot be isolated. No GLM annotation was launched.

## H9-D5. Public release v1.1

The [Hub release](https://huggingface.co/datasets/bond005/bertscore-text-pairs/tree/v1.1) contains 600 sentence pairs. We excluded 1,120 [Gazeta](https://huggingface.co/datasets/IlyaGusev/gazeta#licensing-information) rows from the original 1,720. The first repository was briefly public before the upstream check, then closed and moved to a private archive. The public release has independent history. The builder now joins scores by split instead of comparing unrelated analysis and input paths, which previously left F1 columns empty.

We retained judge ratings, verified pair hashes and added the direct Mistral rating `q_mistral` (Q). Layers were fixed: baseline (RU L20, EN L19), GTE L1 and BGE-M3 L24. Each target excludes only its own missing labels. Cells give Pearson and Spearman correlations, respectively.

| lang | split | target | n | baseline | GTE | BGE-M3 |
|---|---|---|---:|---:|---:|---:|
| en | selection | h | 119 | .869/.776 | .808/.753 | .887/.770 |
| en | selection | Q | 120 | .835/.735 | .783/.734 | .858/.739 |
| en | holdout | h | 119 | .906/.815 | .867/.804 | .911/.815 |
| en | holdout | h_mistral | 118 | .872/.775 | .821/.761 | .889/.797 |
| en | holdout | Q | 120 | .903/.816 | .842/.775 | .910/.820 |
| ru | selection | h | 180 | .713/.709 | .668/.660 | .729/.752 |
| ru | selection | Q | 180 | .766/.756 | .699/.699 | .796/.810 |
| ru | holdout | h | 179 | .763/.742 | .735/.714 | .762/.775 |
| ru | holdout | h_mistral | 180 | .767/.745 | .744/.722 | .773/.779 |
| ru | holdout | Q | 180 | .790/.760 | .754/.730 | .799/.794 |

For holdout Pearson correlation with Q, the 95% intervals for encoder minus baseline were BGE-M3 EN [−0.017, 0.028], RU [−0.018, 0.036]; GTE EN [−0.099, −0.031], RU [−0.064, −0.011]. We used 2,000 paired bootstrap samples by `doc_id`, NumPy `default_rng(42)` per language and percentiles 2.5 and 97.5. The data do not establish a BGE-M3 advantage. No long pairs remain for layer selection.

[XL-Sum](https://huggingface.co/datasets/csebuetnlp/xlsum) restricts use to noncommercial research. An alternative is to pair [Russian Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) leads with article bodies, retaining attribution and revision links. This requires new candidates, annotations and separate testing of transfer to news.

## Original study on the broader corpus (outside the public release)

**Status: study complete — negative result for GTE; BGE-M3 is the new candidate.** H9-D2 implemented and verified. Full v3 protocol (H9-D8) executed: 1 917 structurally comparable pairs (1 080 sentence, 518 short summary, 319 long–long), labelled by Mistral-Small-4 (Simple Criteria Scoring, reference-based pseudo-human labels). **Verdict: BGE-M3 at layer 24 beats legacy on every domain and language** (holdout: EN long–long 0.869 vs 0.580; RU 0.686 vs 0.650; short summary EN 0.850 vs 0.592). GTE-L1 not adopted (v2 verdict unchanged). The v2 pooled negative result and the v3 reference-based result are reported separately. H9-D5 (dataset `bond005/bertscore-text-pairs`) and H9-D6 (idf: negative, uniform stays) are complete. Conclusions are limited to agreement with model judges; no human ratings are used.

## H9-D1. Protocol freeze (pilot scope)

1. **Triples.** RU: `IlyaGusev/gazeta` (personal noncommercial use only), indices 19, 21, 44, 53 of the E7-D1 frozen sample (`data/gazeta_sample.jsonl`). EN: `alexfabbri/multi_news` (license “other”, research use only), test-split lines 1, 7, 23, 41 fetched by ranged HTTP. Texts are sent to the judge for inference only; nothing is redistributed. Hashes: SHA-256 of D, C, R per row in `data/h9-pilot/pairs.jsonl`; manifest in `pairs.meta.json`.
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

## H9-D3. Layer selection and context effects — final measurements

Selection set (2 300 pairs after the coverage extension; 2 145 valid GLM labels): primary-group (513–8 192) Pearson with H_GLM — RU: legacy 0.235, GTE-8192 L1 0.290, L2 0.298; EN: legacy 0.157, GTE-8192 L1 0.069, L11 0.327, L12 0.231 (GTE-512 L12 0.441). **Layer frozen: L1** (common layer, mean primary-group Pearson across languages 0.179 — maximum; ties unused), confirmed on the extended data and recorded before the holdout evaluation.

F1 coverage: the judge H spans [0, 1] (RU 71% / EN 51% of pairs below 0.2; 12–13% above 0.8), while raw GTE-L1 F1 stays within [0.71, 1.0] — the metric compresses the scale even on adversarial non-paraphrases. Legacy models spread wider (RU RoSBERTa down to ≈0.62). This asymmetry is a finding about the metric configuration, not a sampling defect.

## H9-D8. Results (v3, reference-based protocol)

Selection (Pearson r with Q, best layer per language, domain `long–long`):

| Language | GTE-8192 | BGE-M3-8192 | Legacy |
|---|---|---|---|
| RU | 0.812 (L4) | **0.846** (L24) | 0.789 |
| EN | 0.804 (L0) | **0.906** (L24) | 0.632 |

Holdout (frozen layers, per H9-D7):

| Domain | Language | GTE-8192 | BGE-M3-8192 | Legacy |
|---|---|---|---|---|
| long–long | RU | 0.673 | **0.686** | 0.650 |
| long–long | EN | 0.763 | **0.869** | 0.580 |
| short summary | RU | 0.735 | **0.781** | 0.700 |
| short summary | EN | 0.762 | **0.850** | 0.592 |
| sentence | RU | 0.761 | **0.799** | 0.790 |
| sentence | EN | 0.590 | **0.648** | 0.629 |

**Verdict:** BGE-M3 at layer 24 is the strongest encoder across every domain and language. The F1 range of BGE-M3 on sentence pairs spans [0.44, 1.00] — much wider than GTE's [0.71, 1.00], resolving the scale-compression problem. Both the long-context and the encoder hypotheses are confirmed for BGE-M3; GTE remains non-competitive.

## H9-D4. Acceptance and decision — verdict: keep E2/E3

Holdout (40 documents, 1 180 pairs; GLM: 1 108 valid, Mistral: 1 085 valid; inter-judge agreement r = 0.83–0.85 on S/F/H). Paired 95% bootstrap intervals of correlation differences (2 000 document resamples, seed 42), frozen layer L1:

| Comparison, bucket | EN, GLM | EN, Mistral | RU, GLM |
|---|---|---|---|
| gte-8192-L1 − legacy, 513–8 192 | **−0.82 [−0.95, −0.73]** | **−0.89 [−1.04, −0.76]** | −0.00 |
| gte-8192-L1 − legacy, ≤512 | −0.071 [−0.105, −0.039] | −0.031 [−0.066, +0.001] | −0.080 [−0.112, −0.049] |
| gte-8192-L1 − gte-512-L1, 513–8 192 | −0.006 | — | −0.009 |

Prespecified criteria (frozen before the holdout): primary-group lower bound > +0.05 — **FAIL** (strongly negative on EN for both judges; ≈0 on RU); short-pair noninferiority −0.05 — **FAIL** (lower bounds −0.039…−0.112); long-context benefit vs GTE-512 — **none**. Both judges confirm; replacement is not recommended. The study's negative result is sufficient evidence to close H9 with E2/E3 unchanged (H9-D4: “A negative result with sufficient evidence completes the study”).

Recorded observation for future work: on EN the late GTE layers (L11/L12) match or exceed legacy on the primary group (r 0.61–0.73 vs 0.61–0.67), while RU prefers early layers — the common-layer criterion (H9-D3) forced L1, which is weak for EN. A per-language layer choice is a different configuration and is not adopted post hoc (see H9-D7).

**Stratified correlation (post-hoc diagnostic).** Splitting the pairs by granularity resolves the pooled verdict: A — reference perturbations (the classic “two summary variants” use): legacy ≈ GTE (0.56/0.60 vs 0.55/0.60, both judges on the holdout) — **no advantage**; B — extractive-vs-abstract (lead-N baselines): GTE-8192-L1 beats legacy consistently (+0.09…+0.11: 0.699/0.755 vs 0.606/0.647) — and the gain comes from the encoder, not the context length (gte-512 vs gte-8192 on the primary group ≈ 0); C — sentence pairs (PAWS-style): legacy clearly better (0.669/0.684 vs 0.509/0.536) — GTE-L1's scale compression (random-pair baseline b ≈ 0.77) cannot discriminate adversarial paraphrases. The pooled primary-group criterion mixed these strata with opposite winners, which both produced the negative verdict and made the pooled correlation unstable (the RU selection/holdout swing). The canonical BERTScore use case (comparable-granularity summary variants) is stratum A/C — where GTE provides no benefit.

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
