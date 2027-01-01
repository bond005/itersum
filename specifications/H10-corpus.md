# H10. Corpus and annotation contracts

[Русский](H10-corpus_ru.md) · [Protocol D1](H10-natural-answers.md) · [Execution D5–D6](H10-execution.md) · [Exact prompts](H10-prompts.json)

**Revision 1, implementation pending.** Order: D4a → independent D2, D3a and D3b → D4b and D4c. Common fields and rules apply to all tracks. Quality has a task-specific interpretation.

## H10-D4a. Data, rights and splits

Run root `runs/H10/<run_id>/` outside version control. Each table name means `<name>.jsonl`, UTF-8, one record per line, LF. Fields are required by default, strings nonempty, `?` permits null with reason, `[]` denotes an array. The key comes first. Reject unknown fields and duplicate keys. Validate types without coercing strings to numbers. Public D6c tables are projections of these files.

| File | Fields and meaning |
|---|---|
| `sources` | `source_id, dataset, revision, locator, retrieved_utc, language, license, attribution, use_ok, send_ok, redistribute_ok, reviewer, review_ref, raw_sha256, clean_sha256, page_id?, qid?, parent_ids[], domain, topic_id` — three independent Boolean permissions for processing, external transmission and redistribution. `language=ru/en`. IDs are strings |
| `texts` | `text_id, source_ids[], language, role, text, sha256, sections[], lengths` — normalized text; `role=source/reference/candidate/translation/anchor`; sections `{id,start,end}` in half-open Unicode code point offsets. `lengths` counts tokens including framing specials per applicable D5a tokenizer |
| `tasks` | `task_id, track, task, language, domain, topic_id, group_id, split, instruction, evidence_ids[], reference_id, target_bin, provenance, reserved` — `track=A/B/C`; reference or anchor; `provenance=editorial/expert/model`; `reserved` flags a transfer topic |
| `pairs` | `pair_id, task_id, candidate_id, origin, variant, bin_ref, bin_cand, status, reason?` — `candidate_id` references `texts`; `origin` identifies generator, translator or page; `variant=core/transfer/translation/related/distant`; a failed generation without text exists only in the attempt log |
| `comparisons` | `comparison_id, task_id, left_pair, right_pair, stratum` — C, distinct pairs for one task in canonical `pair_id` order; `stratum=hard/easy`. Derive late evidence separately per D3b |
| `reviews` | `review_id, item_id, reviewer_id, kind, view, order, score?, coverage?, support?, choice?, evidence[], reason?, status, request_id?` — pair or comparison `item_id`, `kind=human/model/translation_check`, `view=0/1/2`, `order=RC/CR/LR/RL`, integer ratings 0–10, `choice=left/right/tie/insufficient` in canonical order. Pseudonymize human IDs |
| `labels` | `item_id, mistral?, glm?, quality?, human?, choice?, human_choice?, n_valid, status, reason?` — D4b–c aggregates. Numbers in 0–1. For C store preference instead of scalars. For B store additional coverage and support medians in `facts(item_id,reviewer_id,coverage,support)` |
| `exclusions` | `event_id, stage, item_id, reason, detail, replacement_id?` — complete selection trail including rights denials and technical failures. Retain only permitted metadata for excluded materials |

Record statuses: `ok`, `excluded`, `failed`, `pending`; require reasons for the last three in the record or log. Never impute zero for missingness. `0` is a valid judgment. For `ok`, require all applicable fields, valid foreign keys and matching reference and candidate languages. Unresolved statuses cannot enter primary analysis.

`register.jsonl` (input to the `sources` stage, not a public table) lists candidate rows with `locator` (local path), `dataset`, `revision`, `language`, `license`, `attribution`, the three permissions, `reviewer`, `review_ref`, `retrieved_utc` and optional `page_id`/`qid`/`parent_ids`/`domain`/`topic_id`. The stage checks the file exists, hashes raw bytes, applies the normalization below and emits `sources` with computed `raw_sha256` and `clean_sha256`; the register itself stays outside version control.

Normalize CRLF/CR to LF, Unicode NFC, trim outer whitespace only, preserve case, numbers, negations, headings and paragraph order. Hash UTF-8 bytes with SHA-256. Stable IDs are SHA-256 of canonical JSON (D6a) arrays `[type, components...]`: source uses dataset, revision and locator; text uses role, sorted sources and hash; task uses track, language, task locator and reference ID; pair uses task, origin and candidate ID; comparison uses sorted pair IDs; review uses item, judge, instruction version, variant and order. Keep identical outputs of different models with different IDs. A key collision with differing contents stops the stage.

### Control records and examples

Store `split.jsonl(group_id,split,reserved,source_ids[])`, `lineage.jsonl(item_id,parent_ids[],operation,request_id?,flags[])` and `wiki.jsonl(qid,ru_source,en_source,dependence,claims_ru[],claims_en[],a,b,stratum,translation_ids[],review_ids[])`. Use one B QID per `wiki` row, with adjudicated claims `{text,section_id,supported}`. Combine parents for one item in `lineage`; link translations to their immediate source and comparisons to both texts. A `translation_check` references the translation `text_id` and records `pass` or defects in `reason`. Mask explicit generator identifiers in a rater copy, logging substitutions and preserving the original for scoring. If masking would change meaning, flag compromised blinding.

Acceptance examples: coverage of 9/10 and 6/10 yields W3 (compare exact fractions); 8/10 and 7/10 yields W2. Choosing the left article in both orders is a reversal. A QID spanning `development` and `test`, a missing reference or a repeated section ID is an integrity failure. Sending a document with `send_ok=false` to an external translator must result in zero calls.

### Source register and eligibility

| Source | Permitted pilot role | Check |
|---|---|---|
| [IBM MTRAG](https://github.com/IBM/mt-rag-benchmark/tree/e0970de1b1207c2a9506adf238e6e1a22037e38a), `mtrag-human/generation_tasks/reference.jsonl` | A, fully answerable English `grounded_qa`. `input` through the last question, `contexts[].text`, separate `targets[0].text` | `Answerability=["ANSWERABLE"]`, single target, nonempty evidence. Check authorship and rights per passage. Model references remain secondary. Exclude entire conversations from H9 `mtrag_tasks.csv` |
| [Wikimedia dumps](https://dumps.wikimedia.org/) RU/EN, [Wikidata](https://www.wikidata.org/wiki/Wikidata:Database_download) | A question and overview material; B and C full articles. Take the last complete snapshots before a common manifest cutoff | Before sampling record dates, filenames and checksums. For pages retain `oldid`, permalink, contributor history, revision license and change notice. For relations retain QID version and sitelink pairs |
| Commissioned expert tasks RU/EN | A primary long `grounded_qa` source: an expert writes the question and reference from cleared documents before generation; another verifies against sections | Record use and publication permission, supporting sections for each key claim and verification outcome. Unresolved contradictions exclude the task |

This list is closed until a manifest change. Never inherit approval from an earlier release. Check the rights chain for derivatives including provider terms. Uncertainty denies the relevant operation. Exclude `use_ok=false`; forbid external calls for `send_ok=false`; suppress texts, translations and reconstructive fields for `redistribute_ok=false`. Admit only fully cleared records free of personal and confidential data to the main open corpus. Keep a separate list of permissible locators for others. Check attribution, license compatibility and share-alike before setting a collection license. Project code remains Apache-2.0.

### Grouping before generation

Build connected components by shared primary QID, document, conversation, task topic `topic_id`, revision, translation, derivative and exact source or reference hash. Incidental linked entities do not merge groups. For sources and references of at least 50 words compare sets of word five-grams (`casefold`, Unicode `\w+`), merging at Jaccard ≥0.85. Check short and cross-language duplicates by locators and manual review. Check H9 v3.0 and available source manifests, exclude matches and disclose incomplete coverage. Flag repeated generic refusals separately. New overlap quarantines affected groups until rechecked before test disclosure.

`group_id` hashes sorted primary material IDs in the component. Pilot and descendants stay in `pilot` forever. Reserved topics enter `test` with a separate flag. For the rest, `u = int(SHA256(UTF8("42:" + group_id)),16) mod 100`: 0–49 `development`, 50–69 `validation`, 70–99 `test`. These yield expected proportions 50/20/30. Freeze the map and report realized counts by language, task, length and domain. Fill quotas in hash order from reserves within each split. If short, expand the register before scoring or document shortfalls. Never change seeds to improve results. For C select neighbors inside the assigned split and account for repeated articles in uncertainty estimates.

## H10-D2. Independent answers A

Pilot per language: 100 tasks, 20 per GTE reference length bin: 1–512, 513–1,024, 1,025–2,048, 2,049–4,096 and 4,097–8,192 inclusive. Within each target 12 `grounded_qa`, 4 `explanation`, 2 `single_summary`, 2 `multi_summary`. Require at least two documents for the last task. Never pad to fill quotas. Save both actual lengths, their cross-tabulation and an `overflow` group. Evidence length does not define answer length. For a Wikipedia overview remove the lead and its copies from inputs; a second expert verifies that the body supports key lead claims.

Core generators: `Qwen/Qwen3-8B`, `bond005/meno-lite-0.1-gguf` (`IQ3_M`), `unsloth/gemma-4-E4B-it-GGUF` (`Q3_K_M`). Reserve a fourth family per D6a. Pilot up to 800 pairs across both languages. In the main study run the fourth model only on test after selection freeze. Generators provide variation. Quantization effects are outside scope.

For each model use system message `generator[language]` and canonical user JSON `{instruction,evidence:[{id,text}]}` in task order. `instruction` contains the question, audience, format and any common length request. Replace document IDs by neutral ordinal numbers. Never expose reference, paraphrases or other answers. One complete response per model and task. Retain refusals and wrong-language answers with flags. Treat truncation per D6a. Never compare groups given unequal inputs.

## H10-D3. Encyclopedia articles

Use the main namespace, excluding lists, disambiguation, redirects and administrative pages. Keep all prose with headings; omit navigation, tables, templates, citations and bibliography. Extract internal links and QIDs before stripping markup. Retain the raw snapshot where permitted, parser version and removed-block log. Compare beginning, middle and end against rendered pages for the first ten QIDs. Five domains: history, geography, natural science, technology and culture. Curators assign one primary domain and a narrower topic before rating.

### H10-D3a. Two editions of one entity B

Pilot: 100 QIDs, 20 per domain, up to 200 monolingual pairs. First take two per domain spanning different lengths in hash order, included in the hundred. Manually verify entity identity, use snapshots as of the same cutoff and compare key event dates. From histories, translation notices and bilingual checks mark `independent/plausible_translation/unknown`. Only the first group supports primary inference on independent editions. Independence cannot be guaranteed.

Screen with `d = log(n_ru/n_en)` by word counts. Center by the domain median across cleared pairs. Comparable length means absolute deviation ≤ log(1.5). Rank within buckets by descending linked-QID Jaccard, number and date overlap, similarity of section counts, then hash. An empty union provides no match evidence. Do not use evaluated encoders. For each edition list up to ten central verifiable claims with sections, minimum five. Two bilingual readers independently assess support for each claim in the other edition. A third reader resolves disputed bins before rating. Given directional coverage fractions `a,b`, assign in order W1 if `min(a,b)≥0.9`, W3 if `|a−b|≥0.3`, W2 if `min(a,b)≥0.6`, W4 otherwise. Per-domain W1/W2/W3/W4 quotas: 6/6/4/4. Record empty cells. The bin does not determine the rating.

`translator[target language]` receives only the source edition as a JSON array of `{id,text}`. Translate EN→RU and RU→EN independently. If needed split at section, then paragraph boundaries, preserving IDs and order. Reject a single oversized paragraph. Check every ID exactly once, names, negations, numbers, dates and boundaries; a bilingual reviewer verifies discrepancies against the immediate source. Retry material errors once with a defect list without revealing the target article. A second failure excludes the QID from paired analysis. Repeat both directions with a second translator on every tenth QID in hash order. Treat repeats as sensitivity checks, never extra independent observations.

RU uses the Russian original and EN→RU translation. EN uses the English original and RU→EN translation. Recount lengths after translation. Distinguish omissions, contradictions, date differences and truthful additions. Translation review and edition comparison use different references.

### H10-D3b. Topical relatedness C

Per language select 50 anchors, ten per domain. For each choose three distinct pages: directly linked, same Wikidata class without a direct link, and different domain. First two are W5, third W6. Candidate-to-anchor length ratios must be in [0.67, 1.5]. Select in hash order excluding self and duplicates. Replace infeasible anchors before rating. Three unordered comparisons per anchor, up to 150 per language. W5 vs W5 is `hard`, others `easy`. Nero, Claudius and Soyuz MS-22 illustrate the question; ties are permissible. Links and categories never determine preference.

Collect exact quotes and section IDs before scoring. A `late` label requires supporting evidence starting after 512 GTE content tokens, agreement of two full-text readers and absence of unanimous correct preference by two other readers shown only the opening. Otherwise mark unknown if unchecked. Never sample by metric failures. A separate synthetic control moves the supporting section to first and last positions without changing words, comparing versions separately from natural data.

## H10-D4b. Model judgments

Judges: `mistralai/Mistral-Small-4-119B-2603` without reasoning and `glm-5.3-flash` with `reasoning_effort=low`. Blind both to authors, type, scores, other ratings and split. For A/B use one user message `review + LF + ab + LF + views[i] + LF + JSON`, where `review` is the shared rubric preamble, `ab` the A/B rubric and `views[i]` one of the three views, all from the shared template file keyed by language; for B the shared preamble additionally requests `coverage,support`. Use compact UTF-8 JSON with key order `reference,candidate` for i=0,2 and `candidate,reference` for i=1. Separate conversation per view. Send both texts in full. Require JSON without surrounding prose: nonempty `reason`, integer `score`, plus integer `coverage,support` for B. Reject Booleans and 11. Divide each judge's median per measure by 10. `quality=(mistral+glm)/2` without rounding; likewise for coverage and support. Require all six responses. Example: [10,8,9] and [4,7,5] → 0.9 and 0.5 → 0.7.

For C use `C + LF + JSON{anchor,left,right}`, swapping candidate texts on the second call. Supply arrays of sections with IDs. Check quotes by exact occurrence in the cited section; decisive responses require citations from the anchor and winner. Two orders per judge. Map preferences back to canonical IDs. Any `insufficient` gives an indeterminate result; retain reversals or judge disagreements. Only four identical decisions produce consensus, including a tie. Report disagreement and indeterminacy rates. Never count them as negatives.

## H10-D4c. Human validation

Before collection arrange consent, rights, compensation and de-identification. In the pilot sample at least 20 groups per track and language or all if fewer. Select by hash equally across available length bins, also categories for B and C. Add up to ten largest model disagreements separately and exclude them from agreement estimates for the random sample. D6a determines main test group counts. Select the primary random A panel by group hash before viewing ratings. Keep all candidates together. Keep error analysis separate.

Two independent native or C1+ readers see full texts, neutral IDs and the applicable A/B or C rubric from the shared file in a frozen edition they understand, following the self-contained [assessor instructions](H10-d4c-assessor.md). For B use different people for bilingual D3a checks. Before admission rate five external practice examples, discuss discrepancies and freeze instructions. For A/B mark omissions, contradictions and additions with text evidence and one integer 0–10; for B also coverage and support. For C choose a side, tie or insufficient evidence independently. Randomize presentation and blind to judges and metrics. Repeat one tenth with fresh IDs for stability checks.

`human` is the mean of the first two ratings divided by 10. Use a designated alternate for missing responses. Request a third review for separate analysis at a gap ≥3 or a preference disagreement, preserving originals. Primary C `human_choice` requires agreement between two readers. Report missingness and ties. Compute quadratic weighted kappa, Spearman, mean absolute difference and exact agreement for readers, judges and individual judge–reader pairs; for C use nominal kappa and preference agreement. Compare with averaged ratings using Spearman and absolute error without discretization. D6a defines gates.
