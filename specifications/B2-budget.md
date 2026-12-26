# B2: Budget invariant I1, token counting, prompts

[Русский](B2-budget_ru.md) · PLAN row B2 · Spec v1.4: §5.2 step 1, §7.2 I1, §7.5

Goal: count model tokens in `infra/tokens.py` per the A2 D3 ladder; provide RU/EN templates in `prompts/` with custom overrides; compute `usable`; check the full rendered prompt and the completion reserve before every send. `prompt_tokens + max_completion_tokens == max_input_tokens` is allowed; one token over raises `BudgetViolationError` with zero sends.

## Dependencies

- A2: D1 (usable boundary, representative placeholders), D3 (tokenizer ladder).
- B1: `TokenizerConfig`, `SummarizerConfig`, exceptions, `extra_prompts` field.
- B1 validation gains one check implemented here: `extra_prompts` must contain only known kinds and format correctly.

## Module contracts

| Module | Content |
|---|---|
| `infra/tokens.py` | `TokenCounter` (the D3 ladder), `compute_usable()`, `ensure_budget()` |
| `prompts/__init__.py` | `DEFAULT_TEMPLATES`, `render_prompt()`, `validate_extra_prompts()`, `REPRESENTATIVE_PARAMS` |

## TokenCounter

Constructed once per run: `TokenCounter(backend, tokenizer_name, model_name)`. The tokenizer is resolved lazily on the first `count()` call.

- `count(text: str) -> int` — deterministic integer.
- `fallback_warning: str | None` — set only when tier 3 is used. The engine (C2) copies it into `SummaryResult.warnings`.
- `load_encoding(name)` — the bundled tiktoken encoding (offline).

Resolution ladder (A2 D3):

1. `backend = "auto"`: if `transformers` is importable and `tokenizer.name` looks like a Hugging Face repository (contains `/`), try `AutoTokenizer.from_pretrained(name)`; on `OSError` / `ValueError` / `ImportError` fall to tiers 2–3 silently.
2. Known proprietary / OpenAI-compatible models → `tiktoken` with the static map:

| Encoding | Model prefixes |
|---|---|
| `o200k_base` | `gpt-4o`, `gpt-4.1`, `chatgpt-4o`, `o1`, `o3`, `o4`, `gpt-5` |
| `cl100k_base` | `gpt-4`, `gpt-4-turbo`, `gpt-3.5-turbo`, `text-embedding-3` |

3. Anything else → `tiktoken` with `cl100k_base`; `fallback_warning` mentions the model name and the fallback encoding.

`backend = "tiktoken"` skips tier 1. `backend = "hf"` / `"local"` force tier 1 and raise `InvalidConfigError` when `transformers` is not importable or when the model cannot be loaded.

The two encodings are bundled with the package (`itersum/data/*.tiktoken`, from openai/tiktoken, MIT; sha256 pinned in `NOTICE.md`): counting is fully offline, `tiktoken.get_encoding` is never called (regression-tested), and counts equal upstream (anchors pinned in tests).

## Budget arithmetic

```python
def compute_usable(max_input_tokens, max_completion_tokens, system_tokens, template_tokens) -> int
def ensure_budget(prompt_tokens: int, max_input_tokens: int, max_completion_tokens: int) -> None
```

- `compute_usable` is pure arithmetic: `max_input − max_completion − system − template`. Config validation (B1) rejects `usable < 512` (A2 D1).
- `ensure_budget` is the last line of defense on every request path, including forced final folds: `prompt_tokens + max_completion_tokens ≤ max_input_tokens`, equality allowed, violation → `BudgetViolationError` whose message contains the three numbers. A violation is a programming error; nothing is sent.

## Prompts

Template kinds: `"system"`, `"leaf"`, `"final"`. The system template carries the role, the pass instruction (`{instruction}`, leaf/final) and the user extension (`{extension}`, two newlines before `{question}` when non-empty); the leaf template carries the part framing `{part}`, `{total}`, `{position}` and `{text}`; the final template carries only `{text}`. Defaults for 0.1.0 (wording tunable in G1; tests assert structure, not wording):

- system EN: *"You are a professional summarizer. Produce concise, faithful summaries that keep all key facts, named entities and numbers."*
- system EN: *"You are a professional summarizer. …{instruction}{extension}"* (leaf instruction: "Summarize each given part of the document."; final instruction: "Synthesize the given parts into one coherent summary.")
- leaf EN: *"Part {part} of {total} ({position} of the document):\n\n{text}"*; final EN: *"{text}"*
- RU mirrors with the same placeholders; position words: `начало` / `середина` / `конец` (EN: `beginning` / `middle` / `end`).

`REPRESENTATIVE_PARAMS = {"part": "1", "total": "1", "position": beginning, "text": "", "question": "", "instruction": "", "extension": ""}` — used to compute `usable` at validation (A2 D1). The per-request check uses the actual rendering; C1 guarantees the chunk fits before the send, so `ensure_budget` never fires on legal paths.

`render_prompt(kind, lang, **params) -> str` — pure function. `validate_extra_prompts(extra: dict[str, str]) -> None` — raises `InvalidConfigError` on unknown kinds or on templates that fail to format with `REPRESENTATIVE_PARAMS`; called from B1 validation.

The templates carry no built-in word count: the summary length is bounded
only by the technical `max_completion_tokens` cap. The single user-extension
mechanism is `question` (a `SummarizerConfig` field, default `""`; the
per-call `summarize(..., question=...)` argument overrides it): when
non-empty it is appended to the **system** prompt after the pass
instruction, separated by two newlines, with no prefixes — the base
instruction stays in the system role and the input text stays in the user
role. `extra_prompts` remains the whole-template override escape hatch.
Decisions B2-D2/B2-D3 supersede the draft derivation.

## Errors

- `BudgetViolationError` — I1 violated, zero sends, message contains prompt / completion / input token counts.
- `InvalidConfigError` — `hf`/`local` without `transformers`; malformed `extra_prompts`.
- Tier 3 fallback — warning, not an error (A2 D3).

## Testable examples

1. `count` with an injected whitespace tokenizer: `"Hello world"` → 2.
2. Ladder tier 2 offline: `transformers` import stubbed out, model `gpt-4.1-mini` → `o200k_base`; count equals `len(tiktoken.get_encoding("o200k_base").encode(text))`.
3. Model `gpt-3.5-turbo` → `cl100k_base`.
4. Model `mystery-llm` → `cl100k_base` and `fallback_warning` set, message contains the model name.
5. `backend="tiktoken"`, model `bert-base-uncased` → tier 3 (no HF attempt, warning).
6. `backend="hf"` with `transformers` import stubbed out → `InvalidConfigError`.
7. `ensure_budget`: `max_input=1024`, `max_completion=512`, prompt 512 → ok (equality); prompt 513 → `BudgetViolationError` with `513`, `512`, `1024` in the message.
8. `compute_usable(2048, 512, 100, 200)` → 1236.
9. `render_prompt("leaf", "en", part=2, total=10, position="middle", text="X")` contains `2`, `10`, `middle`, `X`; `criteria="Focus on dates."` adds `Criteria: Focus on dates.`; RU variant contains the RU position word and `Критерии:` prefix.
10. `extra_prompts={"leaf": "Custom {text} {part}"}` overrides the default; unknown kind `"zzz"` → `InvalidConfigError`; template with an unknown placeholder → `InvalidConfigError`.
11. `count` is deterministic: two calls, equal results.

## Acceptance (PLAN B2)

`prompt_tokens + max_completion_tokens = max_input_tokens` is allowed. One token over raises `BudgetViolationError` with zero sends.

## Decision (B2-D3): no built-in word count; user criteria extend the prompts (2026-12-26)

- **The flaw.** The draft derived a requested summary volume from the payload
  size: `target_words = max(30, int(payload_tokens * 0.75))` — roughly the
  input's own word count, a "rewrite at the same length" instruction, not
  summarization; the technical cap then silently truncated (small caps) or
  let the model fill absurd volumes (large caps). A word count inside the
  library mixes a semantic task parameter with technical inference limits.
  `itersum` exists to overcome **technical** limits; semantic length
  constraints, when wanted at all, are the user's call, not the library's.
- **The fix.** (1) The default templates carry no word-count instruction; the
  summary length is bounded only by the technical `max_completion_tokens`
  stop and the compression gate. (2) One user-extension mechanism, `question`
  (config field, default `""`, per-call override): non-empty values append
  to the **system** prompt after the pass instruction, separated by two
  newlines, without prefixes; the base instruction stays in the system role
  and the input text in the user role. (3) `extra_prompts` keeps overriding
  whole templates. `target_words` and `WORDS_PER_TOKEN` are removed from the
  engine entirely.
