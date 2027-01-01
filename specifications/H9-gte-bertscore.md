# H9. Selecting GTE BERTScore for Russian and English

[Русский](H9-gte-bertscore_ru.md) · [Plan](PLAN.md) · [E2: metrics](E2-metrics.md) · [E3: windows](E3-windows.md) · [E4: rescaling](E4-ru-rescale.md)

**Study complete (2027-01-01).** Two protocols, two verdicts:

**v2 (pooled, reference-free coverage labels, GLM+Mistral judges):** GTE-L1 **not adopted**; E2/E3 (RoSBERTa-L20 / RoBERTa-MNLI-L19) stay the default. The common-layer criterion mixed heterogeneous pair strata with opposite winners; the stratified diagnostic (§H9-D4) showed GTE ties on same-granularity perturbations, wins on extractive-vs-abstract (+0.09–0.11), loses on PAWS-style pairs (−0.13–0.20). H9-D6: idf weighting does not improve correlations — uniform weights stay. H9-D5: `bond005/bertscore-text-pairs` published (see H9-D5 for release scope). H9-D7: per-language layer pre-registration criterion added.

**v3 (reference-based SimpleCriteria labels, Mistral-Small-4 only, H9-D8):** Structurally comparable pairs only (1 917: 1 080 sentence + 518 short summary + 319 long–long). **BGE-M3 at layer 24 is the strongest encoder across every domain and language** (holdout: EN long–long 0.869 vs legacy 0.580; RU 0.686 vs 0.650; short summary EN 0.850 vs 0.592). The F1 range of BGE-M3 [0.44, 1.00] resolves GTE's scale compression. Both the long-context and the encoder hypotheses are confirmed for BGE-M3. GTE remains non-competitive (verdict unchanged from v2).

Conclusions are limited to agreement with model judges; no human ratings are used. Progress is recorded in the [stage report](../reports/H9-gte-bertscore.md).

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

Open release of `bond005/bertscore-text-pairs` following [accept](https://huggingface.co/datasets/bond005/accept). CC BY-SA 4.0 applies to compilation and original annotations. Source texts retain their terms.

1. For short pairs allow only `merionum/ru_paraphraser` and `concretejungles/cola-paraphrased` (MIT per source cards). Gazeta permits personal noncommercial use only. Exclude it alongside Multi-News, PAWS and QQP, including derivatives and publication history.
2. Version v2.0: only `reference`, `candidate`, `q_mistral`, `doc_id`, `cand_id`. Group and type support paired comparisons. Paths identify language and split. Verify hashes against `data/h9-public-scores.jsonl`. Reject unapproved sources, duplicates, empty texts and missing or invalid scores. Preserve v1.1 order and values.
3. Recompute correlations per language, judge and split on available ratings. Compare the original encoders, GTE L1 and BGE-M3 L24. No long-context inference is possible without long pairs. Record alternatives and results in the report.
4. Verified on v2.0: 600 short pairs, 144 long pairs and 846 MTRAGEval B pairs, Parquet checksums, EN/RU cards, no Hub API warnings, anonymous loading of both configurations and a version tag. Keep the old Gazeta repository private.

5. **Selection example (verified in both languages).** Every public row must have nonempty `reference` and `candidate` texts and a direct `q_mistral` rating in [0, 1]. The card selects a model and layer by maximum finite Pearson correlation with that rating on `selection`, retaining the first exact tie. Only the chosen configuration is evaluated on `holdout`. Document the judge rubric, agreement checks, errors and absence of human validation.

6. Long answers: generate detailed explanations of original questions and rewrites with Qwen3-8B. Include a full rewrite, shortened answer and a change beyond token 512. Both texts must contain 600–8192 GTE tokens. Separate topics by split. Require a direct Mistral-Small-4 rating on the same scale per pair. Compare 512-token windows retaining all tokens against 8192 on identical pairs separately from sentences. Check both lengths, missing ratings and split overlap.

7. Before paid annotation (proposed): reserve fresh questions with disjoint topics and material, add independent responses generated without seeing the reference, fact swaps and matched early/late edits. Pilot three equivalent prompts for both judges on reference agreement. Hide generator, edit type, metric and other ratings. Preserve ratings separately and take the within-judge median. Check exact agreement, weighted kappa, ties and within-question ordering. Primary endpoint: Pearson correlation of F1 with each judge separately by task and language. Compare contexts at a fixed layer and separately after tuning. Confirmation requires new holdout questions and paired intervals over independent groups. Without human validation, inference remains limited to agreement with model judges.

8. MTRAGEval B: align 93 MTRAG training translations by document IDs and conversation length, resolving ambiguous cases manually. Reserve 48 MTRAG-UN tasks, 12 per class, for evaluation. Split by conversation with aligned translations. Expose only dialogue history and supplied passages to the generator, never the target. The judge sees only the pair and reference agreement instructions. Check uniqueness, context limits, nonempty outputs, disjoint conversations and aligned language splits. Preserve IBM IDs, Apache 2.0 terms, translation provenance and question type outside pair tables. Judge agreement is not an official leaderboard score.

9. Additional candidates: use matched tasks for Meno-Lite 0.1 IQ3_M, Gemma 4 E4B-it Q3_K_M and Qwen3-8B. Record generator in `cand_id`, check alignment by `(doc_id, cand_id)`. Compare generators on common tasks. Never substitute another model for a missing output.

10. Ship separate F1 tables for all GTE and BGE-M3 layers at 512 and 8192 per dataset configuration. Compare identical pairs, maximize finite selection Pearson correlation. For MTRAGEval holdout report agreement on the judge's unique best answer. Exclude judge ties and give 1/k credit if the correct candidate is among k tied metric winners. Test both tie cases, matched coverage and separation of tuning from evaluation.

### H9-D5.1. Fresh long-answer evaluation

Move all 24 existing questions per language to selection and reserve 32 new ones. Use a full rewrite, a shortened answer and a substituted ending after token 512 in both splits. Use distinct topics and keep borrowed endings within splits. Require 600–8192 GTE tokens on both sides. Group questions sharing material for uncertainty estimates. Verify text hashes, completeness and disjoint splits.

Blind judges to provenance, other ratings and metric values. Pilot parsing and sensitivity to ending swaps before holdout evaluation. Use three prompt variants each for Mistral-Small-4 and GLM-5.3-Flash, within-model medians and the equal-weight mean of medians. Preserve individual ratings separately. Check consistency within and across judges and within-question order; no human agreement claim. Never impute failures as zeros. Paid calls are limited to long pairs.

Primary search: all GTE and BGE-M3 layers at full context, RoBERTa-large-MNLI EN (L19), RoSBERTa RU (L20), mBERT (L9/L6) and XLM-R-base (L6) for both languages in 512-token windows with 50-token overlap, identical global matching. Restrict modern encoders to 512 as a separate same-layer comparison. Tune by Pearson with the mean target, evaluate separately for each judge. Check full configuration coverage and baseline parity with the prior implementation.

Verified for release v3.0: 336 long pairs and 2,016 accepted ratings, 120 configurations including the window ablation. The v2.0 counts and schema above describe the earlier tag. Long pairs in v3.0 add `q_glm` and `quality`; select by `quality`. Sentences and MTRAGEval retain `q_mistral`. Human validation remains pending.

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

## H9-D8. Reference-based protocol v3 (pre-registered redesign)

The v2 conclusion holds for the pooled protocol, but the study is redone under the original hypothesis: **does the 8,192-token context of GTE (and BGE-M3) improve BERTScore for pairs where BOTH sides are long, without losses on short pairs?** Judge labels emulate a human comparing two summaries — never document-vs-summary.

1. **Pair structure.** Only structurally comparable pairs: two paraphrased sentences, two summary variants of the same document, two answer variants of the same question. A document is never a side of a pair, and neither is a question paired with its answer. Three domains: **sentence pairs** — human-curated paraphrase/non-paraphrase pairs kept from v2 (ru_paraphraser classes 1/−1, cola-paraphrased, QQP, PAWS; useful canonical data for the metric's classic domain); **short summary pairs** — short human references (Gazeta: personal noncommercial use only, Multi-News research use) with comparable-granularity candidates; **long–long summary pairs** — both sides ≥600 GTE tokens (the direct long-context test: legacy-512 and GTE-512 must window both sides, GTE/BGE-8192 encode both fully). EN long references: GovReport executive summaries (human; research use, recorded). RU long references: Qwen3-8B detailed summaries of long Gazeta articles (synthetic, seed-frozen, hashes recorded — no public long-ref RU corpus exists). Document-scale candidates from v2 (lead510/lead8190, shuffle, mix, rand3, unrelated) are discarded and never enter v3.
2. **Candidates (summary domains, both scales):** `r` (R itself), `paraphrase` (Qwen paraphrase of R), `partial` (first 60% of R's sentences), `perturb` (name/number substitution + negation in R — high lexical overlap, wrong facts), `alt` (Qwen summary of D with a different prompt — a competing system), `fabricated` (R of another document). Sentence-pair domains reuse the v2 pairs as built.
3. **Full-scale coverage.** Within every domain the pairs span the whole semantic range — identical/paraphrase at the top, partial overlap in the middle, unrelated or contradicting content at the bottom — always structurally comparable. The acceptance reports binned distributions of both the metric (raw F1) and the label (Q) per domain; a domain whose pairs cluster in a narrow band is reported as a coverage gap rather than silently pooled.
4. **Judge (labels).** A customized Ragas [Simple Criteria Scoring](https://docs.ragas.io/en/latest/concepts/metrics/available_metrics/general_purpose/#simple-criteria-scoring) definition, pinned in the protocol: the judge sees only C and R and scores 0–10 how completely and faithfully C conveys R's key information (0 = different/contradicting content, 10 = full accurate coverage; the scale definition is frozen before labelling). The target is `Q = score/10`. **Judge model: Mistral-Small-4 only** (vLLM on Cascade, no paid GLM tokens); settings, prompts hash, revision and cache identity are recorded as in H9-D1a. GLM labels from v2 are not mixed.
5. **Protocol.** Selection/holdout split by document (and by paraphrase unit) before labelling (30/10 per language and domain). Layer per language on selection (H9-D7 criterion, primary group = long–long pairs) for GTE and BGE-M3. Acceptance on the holdout, Mistral only: (a) the direct long-context test — GTE-8192 at the frozen layer vs GTE-512 (same layer): paired bootstrap lower bound of Δr on long–long > +0.05; (b) encoder test — GTE-8192 vs legacy; (c) non-regression — the difference on the short domains (sentence pairs and short summary pairs) ≥ −0.05; (d) the same for BGE-M3. Rescale is monotone and excluded from decisions; idf is uniform by default (H9-D6 outcome).
6. **Report.** v3 results are reported alongside v2 with the interpretation difference (reference-based pseudo-human labels vs reference-free coverage labels); no post-hoc mixing of the two targets.

## H9-D4. Acceptance and decision

Run the primary comparison on all valid GLM labels. On IDs scored by both judges, repeat variant comparisons separately per judge and report Pearson and Spearman correlations between judges for S, F and H. Report exclusions caused by each judge's context limit by language and length. Analyze opposite rankings. Apply the criteria below separately per judge. Recommend replacement only when both judges confirm the gain. Retain E2/E3 and document why if results conflict or overlap is insufficient.

- TDD: first demonstrate failing tests with a synthetic encoder. Cover 512/513 and 8,192/8,193 including special tokens on either side, asymmetric pairs, empty side, batch padding, tail retention and cache invalidation. Compare blockwise matching against dense small examples. On the real RU/EN model check agreement with independent direct FP32 hidden-state scoring within `1e-4`, identical nonempty F1 near 1 and no truncation. Repeat E3 for legacy models.
- Evaluate frozen variants once on the sealed holdout. Report paired 95% correlation difference intervals: resample documents with all responses per [E9](E9-thresholds.md) and recompute both correlations and their difference in each replicate. Count undefined replicates. By language and length log document and pair counts, fraction encoded without splitting, errors, warm time per pair, throughput, peak memory, hardware and batch size. Record out-of-memory failures without silently shrinking context. Flush phase, layer and progress logs.
- Before holdout evaluation set short-pair noninferiority margins and resource limits. Recommend replacement per language only if the lower agreement gain bound over E2/E3 in the primary group exceeds the prespecified useful effect, short pairs pass noninferiority and costs meet limits. Claim a long-context benefit only with separate evidence against GTE-512. Keep E2/E3 when uncertain. A negative result with sufficient evidence completes the study.
- Deliver bilingual `reports/H9-gte-bertscore` with commands, configurations, hashes, per-ID results and language decisions. Changing defaults requires separate approval and threshold recalibration. Preserve historical E9 verdicts and keep H4 tasks free of GTE dependencies.
