# B1: Public API and configuration

[Русский](B1-api_ru.md) · PLAN row B1 · Spec v1.4: §6.3, §7.1, §7.3

Goal: define the public surface of release 0.1.0: the immutable `SummarizerConfig` with its nested sections, validation and JSON round-trip, the facade functions `summarize` / `summarize_async`, the result object `SummaryResult` (with `UsageStats`), and the exception hierarchy. `InvalidConfigError` and `EmptyInputError` must be raised before any contact with the LLM.

## Dependencies

- A2: D1 (the `usable = 512` boundary), D3 (the tokenizer ladder). Validation of `usable` reuses the token counter from B2.
- B2: `infra/tokens.TokenCounter` provides the counts used in validation.
- Module layout: §6.3. Tests mirror modules under `tests/` (§6.3).

## Module contracts

| Module | Content |
|---|---|
| `itersum/__init__.py` | Exports `summarize`, `summarize_async`, `SummarizerConfig`, `SummaryResult`, and the four exceptions |
| `itersum/config.py` | Frozen dataclasses `SummarizerConfig`, `ClientConfig`, `TokenizerConfig`, `ScoringConfig`; validation; `to_json` / `from_json` |
| `itersum/exceptions.py` | `BudgetViolationError`, `InvalidConfigError`, `EmptyInputError`, `AllCandidatesRejectedError` |
| `itersum/api.py` | Thin facade. Both entry points call one shared async engine (`core/summarizer.py`). The sync version runs the coroutine to completion on a fresh event loop and raises if called from inside a running loop |
| `itersum/result.py` | `SummaryResult`, `UsageStats` (frozen dataclasses) |

## Configuration

`SummarizerConfig` is an immutable dataclass with nested immutable sections. Fields, defaults and constraints per §7.1 table 6, adjusted by A2:

| Field | Type | Default | Constraint |
|---|---|---|---|
| `max_input_tokens` | int | required | ≥ 1024 |
| `max_completion_tokens` | int | 512 | 64–8192; a pure technical stop — it never rewrites the instruction |
| `question` | str | `""` | user extension rendered into the system prompt after the instruction, separated by two newlines (E10-D1, B2-D3) |
| `overlap_ratio` | float | 0.1 | 0.0–0.25 |
| `max_depth` | int | 8 | 1–32 |
| `n_candidates` | int | 3 | 1–8; 1 disables scoring |
| `n_candidates_final` | int | 5 | 1–8 |
| `sampling_temperatures` | tuple[float, …] | (0.3, 0.7, 1.0) | non-empty; shorter than `n_candidates` → cyclic repetition |
| `language` | `"ru"` / `"en"` / `"auto"` | `"auto"` | auto: ≥ 30% Cyrillic characters → `"ru"` |
| `grammar_model_en` | str | `agentlans/snowflake-arctic-xs-grammar-classifier` | non-empty |
| `grammar_model_ru` | str | `s-nlp/ruRoberta-large-RuCoLa-v1` | must not start with `agentlans/` (A.4) |
| `readability_model_en` | str | `agentlans/deberta-v3-base-readability-v2` | non-empty |
| `weights` | tuple[float, float] | (0.5, 0.5) | grammar, readability; sum = 1.0 |
| `min_compression_ratio` | float | 0.95 | (0.0, 1.0] |
| `prompt_lang` | `"ru"` / `"en"` | = `language` | when `language = "auto"`, resolves to the detected text language at call time |
| `scoring.backend` | `"auto"` / `"hf"` / `"spacy"` | `"auto"` | auto: `hf` when the `[scoring]` extra is installed, else `spacy` |
| `scoring.spacy_package` | str | `itersum_scorers` | per-language package suffix (`-ru` / `-en`) |
| `client.base_url` | str | from env `OPENAI_BASE_URL` | OpenAI-compatible endpoint |
| `client.api_key` | str / None | from env `OPENAI_API_KEY` | never serialized, never logged |
| `client.model` | str | required for LLM calls | also the default `tokenizer.name`; not in table 6, added as a clarification |
| `client.rate_min_delay` | float | 2.0 | seconds between request starts |
| `client.rate_max_simultaneous` | int | 10 | ≥ 1 |
| `client.rate_max_per_minute` | int | 100 | ≥ 1 |
| `client.retry_times_sec` | tuple[float, …] | (2, 2, 2, 2, 2) | pauses between retries |
| `client.cache_dir` | str / None | None | disk cache directory; None disables the cache |
| `client.reasoning_effort` | str / None | None | reasoning effort for forced-thinking models (low/high/max); None — not sent |
| `tokenizer.backend` | `"auto"` / `"tiktoken"` / `"hf"` / `"local"` | `"auto"` | ladder per A2 D3 |
| `tokenizer.name` | str / None | None | default: `client.model` |
| `trace` | bool | False | populate `SummaryResult.tree` |
| `extra_prompts` | dict[str, str] | {} | custom template overrides (B2) |

## Validation

All checks run at construction and raise `InvalidConfigError` with the field name in the message. Checks, in a deterministic order: type errors; range violations from the table; empty `sampling_temperatures`; `weights` sum ≠ 1.0; `grammar_model_ru` starting with `agentlans/`; `tokenizer.backend` `hf`/`local` without importable `transformers`; `usable < 512` (A2 D1). The first violated constraint is reported.

## JSON round-trip

`to_json()` returns a flat dict with dotted keys (`"client.base_url"`, `"tokenizer.backend"`, …); `from_json(dict)` reconstructs the configuration. `client.api_key` is excluded from `to_json`, from `repr` and from logs; on `from_json` it is re-read from the environment. Round-trip equality holds for every field except `client.api_key` (secret).

## API and result

```python
def summarize(text: str, config: SummarizerConfig) -> SummaryResult: ...
async def summarize_async(text: str, config: SummarizerConfig) -> SummaryResult: ...
```

Both raise `EmptyInputError` for `None`, non-`str`, or whitespace-only text before touching the client.

`SummaryResult` (frozen): `text` (str); `tree` (SummaryTree / None, `None` when `trace=False`; type is defined here, population arrives in C4); `usage` (`UsageStats`: `requests`, `input_tokens`, `output_tokens`, `cache_hits`, `per_level`); `candidate_scores` (dict level → chunk id → list of (temperature, grammar, readability, composite); empty in 0.1.0); `warnings` (list[str]).

## Testable examples

1. `max_input_tokens=1023` → `InvalidConfigError` (message contains `max_input_tokens`).
2. `max_input_tokens=1024`, `max_completion_tokens=4096`, default templates → `usable` < 512 → `InvalidConfigError` (message contains `usable`).
3. A2 D1 outcomes: fake tokenizer makes `usable` 511 / 512 / 513 → error / ok / ok.
4. `weights=(0.6, 0.5)` → `InvalidConfigError`; `(0.5, 0.5)` → ok.
5. `overlap_ratio=0.25` → ok; `0.26` → `InvalidConfigError`.
6. `n_candidates=0` → `InvalidConfigError`; `8` → ok.
7. `sampling_temperatures=()` → `InvalidConfigError`; `(0.2,)` with `n_candidates=3` → cycled to `[0.2, 0.2, 0.2]` (helper `temperatures_for(n)`).
8. `grammar_model_ru="agentlans/anything"` → `InvalidConfigError`.
9. `language="auto"`: text with exactly 30% Cyrillic characters → `"ru"`; 29% → `"en"`.
10. Round-trip: `cfg → to_json → from_json → cfg2`, `cfg2 == cfg`; the JSON dict has no `api_key` key; `repr(cfg)` contains no secret.
11. `summarize("   \n", cfg)` → `EmptyInputError`; fake client recorded zero sends.
12. Invalid config → `InvalidConfigError` at construction, zero sends.
13. `trace=False` → `result.tree is None`.
14. `summarize` and `summarize_async` with the same fake client return identical `text` and `usage` (shared engine, acceptance of B5).

## Acceptance (PLAN B1)

Round-trip configuration through JSON without credentials. `InvalidConfigError` and `EmptyInputError` raised before contacting the LLM. Both language versions of this document agree.
