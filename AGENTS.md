# AGENTS.md

## Working agreement

- Reply in the developer's language. Keep AGENTS.md English-only. Maintain all other Markdown documentation in pairs in the same directory: `*.md` in English and `*_ru.md` in Russian. Update both together, link translations at the top and keep other links in the reader's language. Provide public docstrings and examples in both languages.
- Data-rights decisions rest solely with the lead: when the lead authorizes working with or publishing data, record the decision and proceed; development never pauses on legal grounds or second-guesses the lead's call.
- Among nearly equivalent options, always pick the fastest and simplest to implement, even if slightly worse on other criteria; a study must not drag on because of marginal improvements.
- Long downloads and jobs must be checked within the first minute: if the throughput is far below the link capacity, switch the tool at once (e.g. `wget -c` instead of a crawling `curl`); never let a silent crawl run overnight.
- Long-running jobs (training, evaluation, data generation) must be observable: phase and per-epoch progress goes to their logs with flushes; a silent long-running run is treated as a defect.
- Start with [the work plan](specifications/PLAN.md). Preserve the local, ignored Russian v1.4 PDF; use `pdftotext -layout specifications/*.pdf -` when available. The project uses Apache-2.0 and Python ≥3.11.
- Treat specifications as the semantic layer of the architecture. Describe the current contract, rationale, dependencies, edge cases and acceptance criteria. State what is implemented, verified and pending; update that status in both languages with the work. Keep one authoritative definition per requirement, link to it from the plan, and preserve stable IDs. Replace obsolete requirements in place. Keep change history in Git and measurements, run logs and incident details in reports.
- Before writing tests or implementation, analyze the task and record its decomposition, module contracts, edge cases and acceptance tests in `specifications/<ID>-<topic>.md` and its `_ru.md` companion. Use the same plan ID in both. Use [RAGU](https://github.com/RaguTeam/RAGU) as a design reference.
- Use TDD: demonstrate a failing pytest test, make the smallest change to pass, then refactor and rerun. Use pytest-asyncio for async paths. Measure coverage with pytest-cov (≥85% each for core and scoring) and test sensitivity with mutatest2; review survivors and record tool compatibility issues separately. Include runnable RU/EN examples with public changes. The `test-quality` skill carries the full methodology: the TDD cycle, coverage rules, mutatest2 environment quirks and workarounds, survivor classification and the report format.

## The library

- `itersum`: hierarchical (recursive) map-reduce summarization of arbitrarily long texts for small LLMs with limited context windows. Languages: RU and EN only.
- Terminology trap (§1.4): the method is **hierarchical/recursive** summarization, not "iterative summarization" (which in literature means Chain of Density / Self-Refine — regenerating one summary). The central class is nevertheless named `IterativeSummarizer`; there "iteration" = one fold level. Don't "fix" this or conflate the terms.
- Public API (§7.3): `summarize(text, config) -> SummaryResult`, `summarize_async(...)`, immutable dataclass `SummarizerConfig`, `SummaryResult` (text, tree, usage, candidate_scores, warnings). Exceptions: `BudgetViolationError`, `InvalidConfigError`, `EmptyInputError`, `AllCandidatesRejectedError`.
- Keep `api.py` a thin facade over async `core/`. Inject token counting and LLM access from `infra/`; isolate `scoring/` from orchestration. Keep RU/EN templates in `prompts/`. Mirror modules under `tests/` (§6.3).

## Hard invariants (§7.2)

- I1: count the full rendered prompt with the configured tokenizer before every send, including forced final folds. `prompt_tokens + max_completion_tokens > max_input_tokens` raises `BudgetViolationError`. A2 requires `usable >= 512`.
- I2 progress: a level's total tokens must never grow; < 5% compression → warning + forced final fold.
- I3 coverage: level-0 chunks must cover 100% of the input (overlap allowed, gaps not).
- I4 determinism: score tie → candidate with the lower temperature index wins.

## Scoring subsystem — easy to get wrong

- Language routing is mandatory. EN grammar: `agentlans/snowflake-arctic-xs-grammar-classifier`; RU grammar: `s-nlp/ruRoberta-large-RuCoLa-v1`; EN readability: `agentlans/deberta-v3-base-readability-v2`; RU readability: **no HF model** — proxy heuristic only (mean sentence length, share of long words, lexical diversity).
- `grammar_model_ru` set to any `agentlans/*` must raise `InvalidConfigError` (Appendix A: arctic-xs is random on RU, 7/12 pairs p≈0.77; RuCoLa 12/12 p<0.001; A.4: arctic-xs on RU only catches surface token typicality, not morphosyntax).
- Positive class must come strictly from `config.id2label`; never substring-search label names ("grammatical" is a substring of "ungrammatical").
- The scoring backend is `hf` only (transformers, lazy-load, extra `itersum[scoring]`). The distilled spaCy student pipeline and its `scoring.backend="spacy"` option were retired with F1-D22 in favor of the pairwise reranker `bond005/gte-accepter`; the pointwise builders live in git history.
- Skip scoring and model loading for N=1. Leaf and final candidate counts are independent. Keep `transformers` and `torch` optional (`itersum[scoring]`).

## Offline evaluation (§§7.6, 9)

- Keep `itersum.evaluation` and its extras `[eval]` and `[med-eval]` outside runtime imports. `ItersumLM` must respect each lm-eval task's generation limits. Check MIMIC data-use terms before access or publication.
- Preserve task-native metrics; report `compute_metrics` separately per task. ROUGE implementations differ. Record BERTScore model, layer, rescaling and configuration hash. See plan E1–E9 for protocols and release thresholds.
- Out of scope: extractive summarization, fine-tuning the summarizer LLM, languages beyond RU/EN, GraphRAG-style methods.
