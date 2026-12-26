# B5: Single-pass release 0.1.0 and the first example

[Русский](B5-example_ru.md) · PLAN row B5 · Spec v1.4: §5.2 step 2, step 3a, §7.3

Goal: ship the minimal working engine: a short document is summarized in one pass through both APIs with `n_candidates = n_candidates_final = 1`. Fixed RU/EN responses yield identical text and usage. Evaluation and scoring models stay unloaded.

## Dependencies

- B1 (config, `SummaryResult`, facade), B2 (counter, prompts, `ensure_budget`), B3 (client), B4 (cache, `UsageStats.add_completion`).

## Module contracts

| Module | Content |
|---|---|
| `core/summarizer.py` | `IterativeSummarizer` — in 0.1.0 a single-step engine; the hierarchy arrives in C2 |
| `itersum/api.py` | facade wiring: `summarize` / `summarize_async` → shared engine (B1) |
| `examples/single_pass.py` | runnable example: short document through both APIs, env-configured endpoint |

## Engine behavior (0.1.0)

The engine per run:

1. constructs `TokenCounter` (B2) and counts the input → `n`;
2. computes `usable` with `REPRESENTATIVE_PARAMS` (A2 D1, B2);
3. `n > usable` → `NotImplementedError` (temporary; C2 replaces it with the hierarchy);
4. `n_candidates > 1 or n_candidates_final > 1` → `NotImplementedError` (temporary; D1 replaces it with candidate generation and scoring);
5. `trace=True` → `NotImplementedError` (temporary; C4 replaces it with the summary tree);
6. resolves `language` / `prompt_lang` (B1);
7. renders the `final` template with `part=1, total=1, position=beginning`, `question = question or config.question` в system (B2-D3);
8. `ensure_budget(...)` before the send (B2);
9. calls `complete()` once with `temperature = sampling_temperatures[0]`;
10. builds `SummaryResult`: `text` from the completion, `tree=None`, `usage` via `UsageStats.add_completion`, `candidate_scores={}`, `warnings` = counter fallback warning + cache warnings (B2, B4).

Empty responses are passed through in 0.1.0 (rejection arrives with D1); documented limitation. Superseded by C3: inputs over `usable` now run the hierarchy loop instead of raising `NotImplementedError`.

## Example script

`examples/single_pass.py`: reads `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `OPENAI_MODEL` from the environment; a short EN document; runs `summarize` and `summarize_async`; prints both summaries and usage. Base dependencies only.

## Testable examples

1. Fake transport returns a fixed EN text; `summarize("short text", cfg)` → `text == "fixed"`, `usage.requests == 1`.
2. Fixed RU text → identical behavior.
3. `summarize` and `summarize_async` with the same fake client → equal `text` and `usage`.
4. Input over `usable` (generated 600-token text, minimal legal config) → `NotImplementedError`.
5. `n_candidates=3` → `NotImplementedError`; `trace=True` → `NotImplementedError`.
6. After a full run, `torch` and `transformers` are not in `sys.modules` (subprocess guard, offline fake transport).
7. Example script: a stdlib `http.server` thread returns a fixed completion; `examples/single_pass.py` runs as a subprocess with env pointing at it; exit code 0, stdout contains the fixed text. Offline (localhost only).
8. Zero network in the default suite: the whole B5 test set runs against fake transports.

## Acceptance (PLAN B5)

Process a short document with `n_candidates = n_candidates_final = 1` through both APIs. Fixed RU/EN responses yield identical text and usage. Evaluation and scoring models stay unloaded.
