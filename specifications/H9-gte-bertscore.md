# H9. Selecting GTE BERTScore for Russian and English

[Русский](H9-gte-bertscore_ru.md) · [Plan](PLAN.md) · [E2: metrics](E2-metrics.md) · [E3: windows](E3-windows.md) · [E4: rescaling](E4-ru-rescale.md)

**Implementation status (2026-12-31).** H9-D2 is implemented and verified (real model, FP32 agreement ≤1e-4). The full protocol is executed: selection (2 300 pairs, 2 145 valid GLM labels), sealed holdout (1 180 pairs, GLM and Mistral), layer frozen at **L1** before the holdout evaluation (H9-D3 criterion, confirmed on the extended coverage data), acceptance criteria applied per judge. **Verdict: negative — E2/E3 stay the default; GTE-L1 is not adopted** (EN primary group −0.82/−0.89 vs legacy for GLM/Mistral; short-pair noninferiority and the long-context claim also fail). H9-D5 (release dataset `bond005/bertscore-text-pairs`, license-clean only) and H9-D6 (idf weighting + rescale baselines) are implemented; the idf-variant evaluation on the frozen protocol is the remaining follow-up. Progress is recorded in the [stage report](../reports/H9-gte-bertscore.md).

The study is independent of [H1–H8](H-ru-longsum.md). It tests whether up to 8,192 tokens of context improve agreement with Ragas coverage and factual precision judgments and measures time and memory costs. Following the [BERTScore paper, Appendices B and F.1](https://arxiv.org/pdf/1904.09675), select layers by correlation. Two models provide all H9 evaluation labels: GLM-5.3-Flash for selection and primary validation, Mistral-Small-4 for independent validation. Do not collect or use human ratings. Limit conclusions to agreement with model judges.

## H9-D1. Freeze the protocol first

1. For each language collect triples of source document D, candidate C and reference summary R with varied systems and quality levels. Record sources, permission to send data to the judge and text hashes. Determine the required independent document count and minimum useful correlation gain from pilot variability before opening the holdout. Defer optimality claims if evidence is insufficient.
2. Separate selection, rescaling calibration and final evaluation by source document, including editions, alternative answers and near duplicates. Record IDs, revisions, hashes and seeds. Reserve E6/E7 for a transfer check on saved predictions. Never select a metric by the advantage it gives `itersum` over truncation.
3. For each tokenizer measure both lengths including special tokens without truncation. Report shares by maximum GTE side length ≤512, 513–8,192 and >8,192 per language. Compare on identical IDs. Select primarily on 513–8,192. Check short pairs for material regressions and evaluate overflow separately.

### H9-D1a. Automatic labels

Obtain two scores once per candidate via `ragas.metrics.collections` with `glm-5.3-flash`. The judge sees D and C without system identity, layer or BERTScore values. BERTScore compares C with R. H9-D1 item 3 measures C and R. This lets the judge verify facts omitted from a brief reference against the source.

- [Summarization Score](https://docs.ragas.io/en/latest/concepts/metrics/available_metrics/summarization_score/): `SummaryScore`, `reference_contexts=[D]`, `response=C`. Primary S is the fraction of affirmative answers to questions derived from D (`coeff=0`, no conciseness bonus). Verify with the pinned Ragas version. Freeze one question set per D across candidates, checking language and coverage of beginning, middle and end. If question reuse needs a custom adapter, document it and test parity on fixed judge responses.
- [Factual Correctness](https://docs.ragas.io/en/latest/concepts/metrics/available_metrics/factual_correctness/): `response=C`, `reference=D`, `mode="precision"`. F is the fraction of candidate claims supported by the document. F1 would additionally reward recall of all claims in D despite the selective nature of summarization. Freeze `atomicity`, `coverage` and RU/EN prompts after the pilot.
- Per-candidate target: `H = 2*S*F/(S+F)` when `S+F > 0`, else 0 for two valid zeros. Tests: `(1,1) → 1`, `(0,0) → 0`, `(0,1) → 0`, `(0.5,1) → 2/3`. No questions or verifiable claims, failures, truncation, NaN or values outside [0,1] yield missing labels with reasons. Save S, F, H before aggregation, question and claim counts, status and ID. Reuse identical frozen labels across all layers and models.

Pilot short, long and boundary cases in both languages. Independently relabel part of the pilot to measure variability. Test omissions and fabricated facts and record discrepancies. Estimate costs and obtain budget approval before scaling. Check every full request including reasoning and answer reserves. Exclude overflow with reasons, never substituting the summary or a prefix for D. Show missing rates by length and language.

Pin Ragas version, endpoint, available model revision, decoding settings and prompt hashes. Bound concurrency and retries, account for each attempt. Cache only validated results keyed by inputs and settings. Keep texts, credentials and reasoning out of logs. Test resumption with a mock API to avoid paying again for saved labels. Generate labels separately from BERTScore computation so metric use requires no network access.

### H9-D1b. Independent validation on Cascade

After freezing layers, settings and decision criteria, independently label the RU/EN holdout with [mistralai/Mistral-Small-4-119B-2603](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603) on Cascade. First verify the local weight revision, tokenizer, chat template, reasoning mode, effective server context and Ragas compatibility on separate pilot data. Record versions, launch settings and job ID. Mark validation `BLOCKED` if the model is unavailable.

Both judges receive identical D and C and follow H9-D1a with identical S, F and H rules. Mistral generates its own questions, extracts claims and verifies them independently. Reuse questions only within each judge and document. Isolate caches and test that Mistral receives no intermediate GLM outputs. Save `H_GLM` and `H_Mistral` separately. Never average them or use Mistral to revise layers, prompts or thresholds.

## H9-D2. Encoder and computation

Use `Alibaba-NLP/gte-multilingual-base`. Local revision `9bbca17d9273fd0d03d5725c7a4b0f6b45142062` specifies 8,192 in the model configuration and card versus 32,768 in the tokenizer. Verify actual revision, license, loading code, hidden state access and maximum length in a pilot. Pin reviewed weights, tokenizer and code. Do not enable unreviewed remote code. Cap H9 at 8,192 including special tokens.

- Add a lazy `[eval]` encoder adapter in `evaluation/`. Input: text, revision and layer. Output: IDs, masks and selected layer vectors per token in original order. Use evaluation mode without gradients or sentence pooling. Verify numbering: embedding output at index 0, test layers 1–12. Check installed `bert-score` support first.
- Keep the E2 interface in `evaluation/metrics.py`. Opt in via `berts_config`. Separate encoding from E3 global matching in `evaluation/windows.py`. Encode each fitting side in one pass even when the other overflows. Content capacity equals the model limit less actual special token count. Never silently truncate. GTE overflow with windows disabled raises `InvalidConfigError` including lengths and limit.
- For overflow use E3 windows with updated capacity and initially 50 tokens of overlap. Cover the tail and assemble each position exactly once. For large cosine matrices compute blockwise maxima retaining global row and column maxima. Never average window F1 scores. Follow E3 weighting, special token and empty input rules. Retain P, R and raw F1 for diagnostics.
- Include language, model, revisions, layer, precision, weighting, limit, overlap, assembly and matching rules, implementation version and rescaling settings with baseline file hash in cache identity and reports. Isolate from E2/E3 caches. Preserve existing defaults and results.

## H9-D3. Layer selection and context effects

Compare on identical pairs per language:

| Variant | Purpose |
|---|---|
| E2/E3 defaults: RU RoSBERTa L20, EN RoBERTa-MNLI L19 | Current quality and cost |
| GTE capped at 512 with overlap 50 | Effect of changing encoder |
| GTE capped at 8,192 at the same layer | Context effect with fixed weights |

On selection data test every layer with uniform content token weights. Maximize Pearson correlation `r(raw F1(C,R), H_GLM)` across primary group responses per language. Break ties by lower elapsed time then lower layer number. Choose a common layer by averaging the two language correlations. Constant series give undefined correlation. Freeze choices before holdout evaluation. Report Spearman correlation, association with S and F, length effects and within-document rankings separately.

Test paraphrases, omissions, number or name substitutions, negation and tail changes beyond position 512. Report failures separately: BERTScore cannot guarantee factual accuracy. For optional E4 rescaling estimate fresh means on independent random pairs per language, layer and mode. Check length dependence. Do not transfer E4 constants. Linear rescaling with a shared constant cannot improve within-group ranking.

## H9-D5. Publish the configuration-selection dataset

Package the study data as a Hugging Face dataset (conventions of [bond005/accept](https://huggingface.co/datasets/bond005/accept)) so that the layer/variant choice and the acceptance comparison are reproducible without the private run infrastructure. Provisional repository name: `bond005/bertscore-text-pairs`.

1. **License-clean release only.** The published dataset contains only redistributable texts: `IlyaGusev/gazeta` (MIT), `merionum/ru_paraphraser` (MIT), `concretejungles/cola-paraphrased` (MIT) and Qwen3-8B-generated derivatives of MIT texts. Rows based on Multi-News («other»), PAWS («other») and QQP (Quora terms) are **excluded from the release entirely** (owner decision, 2026-12-31); they remain in the local run artifacts and reports for reproducibility of the study, but no texts, labels or indices of them are uploaded.
2. **Schema.** Per row: `doc_id`, `lang`, `split` (selection/holdout), `source_dataset`, `license`, `cand_id`, `generator` (builder or model), `document`/`reference`/`candidate`, three SHA-256 hashes, `s`/`f`/`h` and `s_mistral`/`f_mistral`/`h_mistral` (nullable), `n_questions`, `n_claims`, `status`, `reason`, judge settings (ragas version, prompts hash, reasoning effort, budgets, identity hash), GTE side lengths and bucket, and the frozen-variant F1 scores (`f1_legacy`, `f1_gte512_L`, `f1_gte8192_L`).
3. **Build and validation.** `scripts/h9_build_dataset.py` writes parquet + SHA-256 checksums + the EN/RU card from the run artifacts and drops every non-MIT row; `scripts/h9_validate_dataset.py` verifies schema, ordering, hashes, the all-MIT rule and the license-per-row rule. Tests exercise both scripts offline on a fixture. Acceptance: in a clean environment `load_dataset(repo, split=..., revision=sha)` reproduces schema, order, values and hashes; corrupted rows or non-MIT rows are rejected.
4. **Release.** Private repository first, dry-run publish, owner authorization, then public with a version tag — the same gate sequence as [H3/H6](H-ru-longsum.md). The dataset does not change any H9-D1..D4 verdict; it documents them.

## H9-D6. IDF and rescale in the shipped configuration

Add token weighting and baseline rescaling to the GTE BERTScore configuration, computed only on the selection/calibration part and validated on the holdout.

1. **Weighting variants.** `uniform` (H9-D2 default) plus two idf modes: `ref-idf` — subword idf over the selection references (the official BERTScore semantics), and `wiki-idf` — subword idf over large external corpora (Russian and English Wikipedia, `wikimedia/wikipedia` `20231101.ru`/`20231101.en`, CC BY-SA/GFDL; only token-frequency facts are derived and shipped). Formula `idf(t) = log(N / (1 + df(t)))` with +1 smoothing; unknown tokens get the smoothing value; special tokens keep zero weight. The idf tables, dump revision, sample size, seed and hashes are recorded and published.
2. **Rescale baselines.** `b` per (language, layer) as the mean raw F1 over ≥100k random same-language sentence pairs drawn from the MIT-clean selection texts (E4-style procedure, fresh constants; E4 values are never transferred). Shared-constant rescaling is monotone — it cannot change rankings or correlations, only readability.
3. **Protocol.** The weighting variant is part of the layer-selection sweep on the selection set; the frozen configuration (encoder, revision, layer, limit, overlap, weighting with its table, baseline) is evaluated once on the holdout. `wiki-idf` is computed on corpora disjoint from both selection and holdout; `ref-idf` and `b` are computed before the holdout is opened and never touched afterwards. TDD: weighting changes scores and cache identity; special/unknown token handling; baseline monotonicity (correlation unchanged up to sign-symmetry tolerance); published table round-trips.
4. **Shipping.** The dataset `bond005/bertscore-text-pairs` carries the frozen configuration; the idf tables ship as data (frequencies are facts, not texts). Acceptance per language: the holdout verdict for the shipped configuration is reported next to the uniform-weight H9-D4 verdict; a weighting change requires the same two-judge confirmation as a layer change.

## H9-D7. Per-language encoder configurations

Allow the BERTScore configuration to differ by language (the BERTScore paper itself selects layers per model, and `lang2model`/`model2layers` in the reference implementation are per-model; per-language is the same idea applied to our bilingual setting).

1. **Pre-registered criterion.** For a candidate encoder, the layer for each language is chosen on the selection data alone: argmax of the primary-group (513–8 192) Pearson `r(raw F1, H_GLM)` within that language; ties — lower elapsed time, then lower layer number. The choice is recorded before the encoder's holdout evaluation.
2. **Evaluation.** The per-language configuration is evaluated on the holdout with the H9-D4 acceptance criteria (both judges, paired bootstrap lower bound > +0.05 on the primary group, short-pair noninferiority −0.05, separate long-context evidence vs the 512 cap). BGE-M3 (`BAAI/bge-m3`, MIT) is the first encoder evaluated under this pre-registered criterion; the GTE per-language numbers computed on the already-examined holdout are reported as exploratory (post-hoc) only and cannot confirm a decision.
3. **Shipping.** If adopted, the shipped metric carries a per-language layer table (like `model2layers`) with hashes; the dataset `bond005/bertscore-text-pairs` records the per-language frozen F1 columns.

## H9-D4. Acceptance and decision

Run the primary comparison on all valid GLM labels. On IDs scored by both judges, repeat variant comparisons separately per judge and report Pearson and Spearman correlations between judges for S, F and H. Report exclusions caused by each judge's context limit by language and length. Analyze opposite rankings. Apply the criteria below separately per judge. Recommend replacement only when both judges confirm the gain. Retain E2/E3 and document why if results conflict or overlap is insufficient.

- TDD: first demonstrate failing tests with a synthetic encoder. Cover 512/513 and 8,192/8,193 including special tokens on either side, asymmetric pairs, empty side, batch padding, tail retention and cache invalidation. Compare blockwise matching against dense small examples. On the real RU/EN model check agreement with independent direct FP32 hidden-state scoring within `1e-4`, identical nonempty F1 near 1 and no truncation. Repeat E3 for legacy models.
- Evaluate frozen variants once on the sealed holdout. Report paired 95% correlation difference intervals: resample documents with all responses per [E9](E9-thresholds.md) and recompute both correlations and their difference in each replicate. Count undefined replicates. By language and length log document and pair counts, fraction encoded without splitting, errors, warm time per pair, throughput, peak memory, hardware and batch size. Record out-of-memory failures without silently shrinking context. Flush phase, layer and progress logs.
- Before holdout evaluation set short-pair noninferiority margins and resource limits. Recommend replacement per language only if the lower agreement gain bound over E2/E3 in the primary group exceeds the prespecified useful effect, short pairs pass noninferiority and costs meet limits. Claim a long-context benefit only with separate evidence against GTE-512. Keep E2/E3 when uncertain. A negative result with sufficient evidence completes the study.
- Deliver bilingual `reports/H9-gte-bertscore` with commands, configurations, hashes, per-ID results and language decisions. Changing defaults requires separate approval and threshold recalibration. Preserve historical E9 verdicts and keep H4 tasks free of GTE dependencies.
