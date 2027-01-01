# itersum: development plan

[Русский](PLAN_ru.md) · PDF v1.4, §§5–10, appendices A and B

Goal: compare recursive abstractive summarization of the entire document with summarizing the beginning once using the same small LLM. Request size, repeated generation costs and loss of facts during reduction require separate checks for algorithm correctness, text quality and resource use.

Order: A → B → C → D → E and F in parallel → G. H follows the E measurements and can run alongside G. Corpus preparation and rights checks may begin after A. Python ≥3.11; Apache-2.0. Close each stage against its stated criteria and saved reports.

Specifications define current requirements, rationale, interfaces, acceptance examples and implementation status. Update both languages together. Git records changes; reports contain measurements and operational details.

## A. Specifications and test quality

| ID | Deliverable | Method | Acceptance |
|---|---|---|---|
| A1 | Specify each task before coding | In `specifications/`, create or update `<ID>-<topic>.md` in English and `<ID>-<topic>_ru.md` in Russian: goal, subtasks, dependencies, inputs, outputs, errors, constraints and examples | Each requirement has a testable example with an expected result. Both versions agree |
| A2 | Resolve algorithm boundaries | Record decisions on `usable = 512` (§5.2 excludes it, §7.3 allows it), oversized forced reductions and base-install tokenizer selection | Define outcomes for 511/512/513, overflow and missing tokenizer. No oversized request can be sent |
| A3 | Set up packaging and CI | Python ≥3.11, `pyproject.toml`, Linux 3.11–3.13, Ruff, strict mypy, pytest and pytest-asyncio. Separate offline tests from model checks | Install the wheel in a clean environment. Run offline without weights or network. Verify README commands for one test and the suite |
| A4 | Apply TDD to each subtask | After A1 write a pytest test, confirm the expected failure, implement the minimum and refactor. Use fake clients, clocks and models | Rerun the focused test and suite. Measure ≥85% line coverage separately for `core/` and `scoring/` with pytest-cov as modules land |
| A5 | Measure test sensitivity | Check mutatest compatibility with a known mutation. Record versions, modules, seed and sample. Start with budget boundaries, source coverage and winner selection | Report killed / (killed + survived) excluding proven equivalent mutants. Add a test or explain each survivor. Report errors and timeouts separately. No numerical target yet |

## B. Single pass, 0.1.0 (2 weeks)

| ID | Deliverable | Method | Acceptance |
|---|---|---|---|
| B1 | Define the API | Immutable `SummarizerConfig` in `config.py` per §7.1. Connect `summarize` and `summarize_async` in `api.py` to a shared engine and `SummaryResult` | Round-trip configuration through JSON without credentials. Raise `InvalidConfigError` and `EmptyInputError` before contacting the LLM |
| B2 | Enforce budget I1 | Count model tokens in `infra/tokens.py`. Render RU/EN and custom templates in `prompts/`. Check the entire prompt and completion reserve before sending | Allow `prompt_tokens + max_completion_tokens = max_input_tokens`. One token over raises `BudgetViolationError` with zero sends |
| B3 | Build `CachedAsyncOpenAI` | Follow [RAGU](https://github.com/RaguTeam/RAGU) in `infra/client.py`: `OPENAI_BASE_URL`, `OPENAI_API_KEY`, rate and concurrency limits, retries for network errors, 429 and 5xx | Simulate 429 → 200, persistent 400 and exhausted retries. Check delays and peak concurrency |
| B4 | Cache responses and track costs | In `infra/storage.py` key responses by model, request and generation settings. Count calls, hits and tokens | With caching enabled, replay needs no network. Changing temperature causes a miss. Logs, cache and traces contain no API key |
| B5 | Ship a first example | Process a short document with `n_candidates = n_candidates_final = 1` through both APIs | Fixed RU/EN responses yield identical text and usage. Evaluation and scoring models stay unloaded |

## C. Hierarchy, 0.2.0 (2 weeks)

| ID | Deliverable | Method | Acceptance |
|---|---|---|---|
| C1 | Split the source | `core/chunker.py`: respect paragraphs and sentences, track offsets and positions, split oversized sentences. Default overlap 10% | I3: interval union covers 100% of input. Test boundary markers, Cyrillic, missing punctuation and 0/10/25% overlap |
| C2 | Process one level | `IterativeSummarizer` in `core/summarizer.py` processes chunks concurrently and merges outputs in source order with `[i]` markers | Complete calls in reverse order. Check order, prompt positions and I1 including markers |
| C3 | Bound recursion | Carry summaries forward without repeated overlap. Check length, `max_depth` and I2 progress. Below 5% compression by default, warn and apply A2 | Test 4/5/6% compression, growth and depth limit. Every path terminates and respects I1 through the final pass |
| C4 | Trace and recover partial failures | With `trace=True` record the tree and per-level usage. Retry one failed chunk with N=1 and temperature 0.2 | Recover source links and total usage from trace. Surface repeated failure. Omit tree for `trace=False` |

## D. Candidate selection, 0.3.0 (2–3 weeks)

| ID | Deliverable | Method | Acceptance |
|---|---|---|---|
| D1 | Generate alternatives | In `core/selector.py` separate leaf and final counts (3 and 5), cycle temperatures and reject empty, truncated or repetitive responses per §7.4 | Test 2/3 final sentence repetitions, exact completion limit and `AllCandidatesRejectedError` after retry exhaustion |
| D2 | Score grammar | `scoring/grammar.py`: EN Arctic XS, RU RuCoLa. Match `id2label` exactly. Separate text language from prompt language | Check grammatical and erroneous pairs from Appendix A, `grammatical` vs `ungrammatical`, and rejection of `grammar_model_ru = agentlans/*` |
| D3 | Score readability | `readability.py`: invert EN DeBERTa's 1–20 scale. In `proxy_ru.py` specify and validate coefficients for sentence length, long-word share and lexical diversity | Hand-check endpoints. Measure correlation with held-out human RU ratings and verify no EN model calls |
| D4 | Select a winner | `composite.py`: normalize within each chunk, define zero-range behavior and apply weights. Lazy-load `[scoring]` and offload computation from the asyncio loop | I4: lower temperature index wins ties regardless of completion order. N=1 skips scoring. Repeated inputs hit cache |

## E. Evaluation, 0.9.0 — experiments complete

**At what lengths and for which documents does a small, context-limited LLM capture more content by summarizing the entire document hierarchically, and at what cost compared with a single pass over the beginning?** Hold the model, context, task and answer budget fixed within each pair. Use N=1 and temperature 0 in E1. Check equivalence on short inputs; measure gains, losses and additional costs on long ones. Candidate selection experiments belong to F2/G1.

Give users recommendations by length and genre: where gains are robust or uncertain, which facts are lost, and how many additional tokens and how much time the method requires. Include uncertainty and error examples. E10 independently tests retention of distant facts. Models and corpora differ across EN and RU, so language alone cannot explain the differences.

| Contract | Implemented or measured | Remaining acceptance work |
|---|---|---|
| [E1](E1-paired.md) | Paired generation and deltas | Full per-ID rows, manifests, isolated caches and resume |
| [E2](E2-metrics.md) | ROUGE and BERTScore | Check hashes and settings in all reports |
| [E3](E3-windows.md) | Global matching over assembled token vectors | Live equivalence check on both languages |
| [E4](E4-ru-rescale.md) | RU baseline and validation complete | Retain hashes and six control pairs |
| [E5](E5-lm-eval.md) | lm-eval adapter | QMSum, question budgets, resource lifecycle, task limits |
| [E6](E6-en-ladder.md) | EN sample available | Full split and controlled comparison |
| [E7](E7-ru-corpus.md) | RU news, legal and fiction samples | Expand fiction and evaluate all three corpora |
| [E8](E8-medical.md) | Four tasks measured | MIMIC-III and paired RadGraph or documented access restriction |
| [E9](E9-thresholds.md) | Threshold checks | Automatic aggregation, uncertainty, error analysis and verdicts |
| [E10](E10-longqa.md) | Question argument and context splitter | Select RU tasks, implement and run bilingual QA |

### Where to start

**Experiments completed 2026-12-30/31; verdicts in the [stage report](../reports/E-stage.md).** [Readiness report](../reports/E-stage.md) · [Current E9 matrix](../reports/thresholds/E9-thresholds.md). The plan controls task status; the linked contracts define acceptance. Historical samples are diagnostic only. Update both translations and the report together when a requirement is verified.

**First task, CPU only:** in `tests/evaluation/test_paired.py`, use a fake client to exercise `usable` and `usable + 1`. Two documents produce four rows; only the second enters the primary population, even if outputs match. Implement E1-D6 in `evaluation/paired.py`. Corpus preparation for E6/E7, E8 access review and the E10 source inventory can proceed concurrently.

### Work sequence

| Step | Input and work | Exit check |
|---|---|---|
| 1. Comparability | E1-D6, E5-D6, E9-D3: separate the question before truncation, compute the budget, capture all levels | Both arms and every fold see the long QMSum query; I1 holds. Lengths, counters and exclusions are auditable by ID |
| 2. Reproducibility | Apply E1-D7 to step 1 rows; verify E2 hashes, E3 models, E4 controls and E5 resource cleanup | Resuming yields the same keys without duplicates. A revision change prevents response reuse |
| 3. Analysis before scaling | E9-D4: check selection, deltas, bootstrap, rejection and missing data against known fixtures | Identical inputs yield consistent JSON and EN/RU reports. A partial sample cannot replace the final matrix |
| 4. Pilot | 2–3 examples per type, including deep reduction, long QMSum and a RU novel. Use scratch output and isolated cache | Record run IDs, checks, costs and full-run resource estimates in `reports/E-stage.md`. Require evidence for steps 1–4 before full E6/E7 |
| 5. Main comparison | E6-D2: pin revisions, verify native limits and all 103 books. E7-D4/D6: validate 30 works, annotations and calibration separation | Separate manifests, 203 EN and 100 RU IDs, 606 arm rows including failures. Keep task-native results separate |
| 6. Other mandatory checks | After shared components pass, E8-D1/D2 and E10-D1 can run alongside step 5. First verify E10 sources, registration, both configs and pilot examples in both languages | Paired RadGraph or documented E8 restriction. E10 results for both languages and windows. E10-D2 is optional |
| 7. Conclusions | E9-D4/D5: verify run inventory, compute statistics, review errors and provide recommendations | Bilingual `reports/E9-statistics`, `reports/E-error-analysis`, `reports/E10-longqa`, `reports/E-stage` and the threshold matrix traceable to primary measurements |

**Before scaling:** A4–A5, Ruff, strict mypy and a separate ≥85% line coverage target for `evaluation/`. Prioritize mutations at selection boundaries, delta signs, counters, missing pairs, budgets and cache isolation. Keep restricted and large raw data outside Git.

**Close E** with reproducible mandatory measurements, test evidence and reports. `NOT-RUN` keeps a mandatory check open. Only documented E8 `BLOCKED` permits a missing measurement. A measured `FAIL` completes the experiment and remains an unmet 1.0.0 requirement. G3 checks release readiness.

## F. Distillation and G. Release acceptance 1.0.0 (G: 2–3 weeks)

| ID | Deliverable | Method | Acceptance |
|---|---|---|---|
| [F1](F1-distillation.md) | Pairwise RU/EN grammatical acceptability (F1-D22b) | `bond005/gte-accepter` is published. Test both text orders and candidate selection | Record licenses, sources, versions, seeds, dataset and weight hashes. Verify training and acceptance sets are disjoint |
| [F2](F2-comparison.md) | Pairwise judge acceptance pending | The pointwise spaCy criteria are retired (F1-D22); pairwise gates are defined in the spec | Measure ranking agreement, holdout accuracy, tournaments, size and CPU throughput against the recorded teachers and hardware |
| G1 | Measure component effects | Vary N=1/3/5, overlap 0/10/20% and positional hints. Hold other settings fixed and record both N values | Publish quality, cost and rationale for defaults in `CHANGELOG.md` and `CHANGELOG_ru.md` |
| G2 | Measure performance | Manually run vLLM on one GPU, 100k tokens, N=3. Record actual chunk count: §8's 8 × 12k falls short even without overlap | End-to-end ≤15 min with I1 and I3. Separately score 24 candidates on CPU in ≤10 s. Report hardware and cache state |
| G3 | Prepare release | License is Apache-2.0: verify consistency of LICENSE, pyproject metadata and README. Check wheel, source archive, installation variants and bilingual documentation following RAGU | In clean environments run examples for short input, a 200k-token book, custom template and disabled scoring. Attach A4–A5, E8–E9, F2 and G1–G2 reports. Document factual accuracy limitations |

## H. Public benchmarks and long-context metrics

**H10 — specified; D6a offline milestones 1–4 implemented; pilot operations started.** [Scientific protocol and decisions](H10-natural-answers.md) · [Collection, annotation and data contracts](H10-corpus.md) · [Evaluation, execution and acceptance](H10-execution.md) · [Offline milestone contract](H10-d6a-offline.md) · [Stages milestone contract](H10-d6a-stages.md) · [Scoring milestone contract](H10-d6a-scoring.md) · [Live providers and final stages contract](H10-d6a-live.md). The D6a offline fixture pipeline (`scripts/h10.py check` for the fixture and manifest, `select` offline), the seven `run` stages with providers, budget, retries, logs and `--resume`, the D5a scoring adapters, the `score` stage (`scores.parquet`) and the D5b statistics (preference accuracy, resampling with Bonferroni intervals, selection frequencies, controls) are implemented and verified under TDD ([milestone 2 report](../reports/H10-d6a-stages.md), [milestone 3 report](../reports/H10-d6a-scoring.md)). Milestone 4 adds the live provider adapters (Z.AI, Cascade vLLM, RouterAI, local GGUF), chat-template rendering with real token counting in `generate`/`translate`, the `validate`/`freeze`/`test`/`export`/`verify` stages with the D5b contrasts and intervals wired into `results.json`, the ten-QID translator `trial` and the D4a register builders ([contract](H10-d6a-live.md), [report](../reports/H10-d6a-live.md)). Operational state, 2027-01-01: the pilot manifest is assembled and passes `check` ([report](../reports/H10-pilot-manifest.md)); the D4a register is approved by the lead (383 MTRAG rows, all three permissions true; the B/C registers remain open); `sources` 383/383 and `split` 379 groups (all `pilot`) are realized; 12 EN `grounded_qa` tasks built (bin 1-512; the upper bins await Wikipedia/expert tasks — D2 quotas are never padded); the live smoke run passed (6 pairs from three distinct generators, 36 judge reviews, I1 counter verified against server usage, ≈1.2 RUB, [report](../reports/H10-smoke.md)); pilot A-track generation 36/36 pairs done, judge review in flight. Decision thresholds δ=0.02 and ε=0.02 and the pilot budget caps are approved (study lead, 2027-01-01); reviewer assignments remain pending. Human annotation is limited to a ~120-response calibration panel (lead, 2027-01-02): labels at scale come from the pinned frontier LLM judges calibrated against the panel; the D3a bilingual claim checks follow the same calibration philosophy (lead, 2027-01-02 — the fewer manual annotations, the better). Pilot and main runs require separate frozen manifests. H10 neither changes production defaults nor blocks G3.

**Planned, independent of G3 — complete.** [H1–H8: RuLongSum](H-ru-longsum.md) covers E7 data, two Hub releases and one harness PR. [H9: RU/EN GTE BERTScore](H9-gte-bertscore.md) is complete: v2 (pooled protocol, GTE not adopted) and v3 (reference-based protocol, BGE-M3 L24 is the recommended encoder) — see the [stage report](../reports/H9-gte-bertscore.md). H9 does not block publication or change E9 thresholds. [Public H9-D5 release](https://huggingface.co/datasets/bond005/bertscore-text-pairs): 1,782 pairs and 120 configurations per language. H9-D5.1 uses two judges and 32 fresh long-answer holdout questions per language.
