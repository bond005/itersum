# itersum: development plan

[Русский](PLAN_ru.md) · PDF v1.4, §§5–10, appendices A and B

Goal: compare recursive abstractive summarization of the entire document with summarizing the beginning once using the same small LLM. Request size, repeated generation costs and loss of facts during reduction require separate checks for algorithm correctness, text quality and resource use.

Order: A → B → C → D → E and F in parallel → G. Corpus preparation and rights checks can start after A. Estimates follow §10. All tasks are open. Close a stage when all mandatory rows pass and reports are saved. Resolve the identified ambiguities before implementing the affected behavior.

## A. Specifications and test quality

| ID | Deliverable | Method | Acceptance |
|---|---|---|---|
| A1 | Specify each task before coding | In `specifications/`, create or update `<ID>-<topic>.md` in English and `<ID>-<topic>_ru.md` in Russian: goal, subtasks, dependencies, inputs, outputs, errors, constraints and examples | Each requirement has a testable example with an expected result. Both versions agree |
| A2 | Resolve algorithm boundaries | Record decisions on `usable = 512` (§5.2 excludes it, §7.3 allows it), oversized forced reductions and base-install tokenizer selection | Define outcomes for 511/512/513, overflow and missing tokenizer. No oversized request can be sent |
| A3 | Set up packaging and CI | Python ≥3.10, `pyproject.toml`, Linux 3.10–3.12, Ruff, strict mypy, pytest and pytest-asyncio. Separate offline tests from model checks | Install the wheel in a clean environment. Run offline without weights or network. Verify README commands for one test and the suite |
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

## E. Benchmarking, 0.9.0 (3–4 weeks with F)

| ID | Deliverable | Method | Acceptance |
|---|---|---|---|
| E1 | Define paired comparison | Compare against one pass over the first `usable` tokens. Pin model, tokenizer, dataset and task revisions, sample, generation settings, output cap and hardware | Both methods use identical documents and limits. Report length, cost, time, errors and metric deltas per ID. Keep references out of generation |
| E2 | Build `itersum.evaluation` | `metrics.py`: `compute_metrics(candidates, references, lang, metrics)` with `[eval]`. ROUGE-1/2/L and BERTScore: RU `ai-forever/ru-en-RoSBERTa` L20, EN `microsoft/deberta-xlarge-mnli` L18, fast EN `roberta-large` L17 | Check reference pairs. Include model, layer and rescaling configuration hash in reports and cache keys. Changing layers invalidates scores |
| E3 | Evaluate long outputs | BERTScore windows of 510 tokens, stride 460. Specify unequal-window alignment and overlap weighting before coding. Compute length-weighted F1 | For 510/511/1200 tokens and a short reference verify tail coverage and agreement with hand calculations |
| E4 | Validate RU rescaling | `baselines.py`: 200,000 random news and Wikipedia pairs. Apply `rescale_with_baseline` consistently across languages. Compare L20 and L23 in `scripts/test_bertscore_ru.py` | Save baseline file hash and six control pair results. Check ordering: identical > paraphrase > unrelated |
| E5 | Integrate lm-eval | `lm_eval_backend.py`: `ItersumLM` adapter, YAML in `tasks/` via `--include_path`. Honor `max_gen_toks`, `until`, decoding mode and QMSum query | Test stopping and length on a small sample. Preserve native task metrics alongside E2. Never average incompatible ROUGE implementations |
| E6 | Evaluate EN by length | `cnn_dailymail`; `longbench_gov_report`, `longbench_multi_news`, `longbench_qmsum`; cross-check `scrolls_govreport`; `infinitebench_longbook_sum_en`. Sample 50 documents per tier and the entire ultra-long split | Record allocation of the 50 examples across tasks. Check split name against pinned InfiniteBench revision; use local YAML with `longbook_sum_eng` if needed |
| E7 | Prepare RU | Freeze a Gazeta sample and 20 legal documents of 20–80k tokens each. Two independent annotators write references, a third adjudicates | Verify annotation completeness, rights and separation from calibration. Define Cyrillic ROUGE preprocessing and test nonempty matches before running |
| E8 | Run medical evaluation | Before access check PhysioNet and MIMIC mirror terms, permitted environment and publication rights. `[med-eval]`: `mimic_repsum` with F1-RadGraph, BLEURT and native metrics; separately `mts_dialog`, `meqsum`, `mediqa_qa2019`, `meddialog_qsumm` | Use test splits and a fixed MIMIC sample if budget-limited. Report missing counts. F1-RadGraph ≥ baseline. Mark blocked if permission is missing |
| E9 | Evaluate §9.2 thresholds | Report E1 and E2 by task. Compute `longbench_gov_report` ROUGE-2 separately from native ROUGE-L | ROUGE-2 F1 ≥0.12 RU and ≥0.15 EN on GovReport; show E1 deltas alongside. BERTScore F1 ≥ E1 + 0.01 for both languages. Reject ≤5% of candidates |

## F. Distillation and G. Release acceptance 1.0.0 (G: 2–3 weeks)

| ID | Deliverable | Method | Acceptance |
|---|---|---|---|
| F1 | Prepare four spaCy models | Verify teacher licenses including RuCoLa. Use ≥200k sentences per model. Sample binary labels via Bernoulli trials, train TextCatBOW and calibrate on held-out data | Save versions, seeds, dataset and weight hashes. Verify training, calibration and acceptance sets are disjoint |
| F2 | Compare with D teachers | Measure each model's size and single-thread CPU throughput. Check pair ranking and Spearman correlation | Pair accuracy ≥ teacher − 0.05; ρ ≥0.85; ≥20k sentences/min; ≤50 MB. Publish passing models separately and retain HF support |
| G1 | Measure component effects | Vary N=1/3/5, overlap 0/10/20% and positional hints. Hold other settings fixed and record both N values | Publish quality, cost and rationale for defaults in `CHANGELOG.md` and `CHANGELOG_ru.md` |
| G2 | Measure performance | Manually run vLLM on one GPU, 100k tokens, N=3. Record actual chunk count: §8's 8 × 12k falls short even without overlap | End-to-end ≤15 min with I1 and I3. Separately score 24 candidates on CPU in ≤10 s. Report hardware and cache state |
| G3 | Prepare release | Resolve licensing (`LICENSE`: Apache-2.0, §8: MIT). Check wheel, source archive, installation variants and bilingual documentation following RAGU | In clean environments run examples for short input, a 200k-token book, custom template and disabled scoring. Attach A4–A5, E8–E9, F2 and G1–G2 reports. Document factual accuracy limitations |
