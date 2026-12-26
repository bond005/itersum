# A2: Algorithm boundary decisions

[Русский](A2-decisions_ru.md) · PLAN row A2 · Spec v1.4: §5.2, §7.1, §7.3

Status: recorded 2026-12-23. These decisions resolve the ambiguities listed in PLAN A2. They are normative for B1 (config validation), B2 (token counting), C1 (chunker) and C3 (recursion bounds). The PDF is not edited; where it conflicts with this document, this document wins.

## D1. Boundary `usable = 512`

Conflict: §5.2 step 1 declares the configuration invalid when `usable ≤ 512`; §7.3 table 8 declares it invalid when `usable < 512`.

Decision: the normative requirements section §7.3 wins. `usable` is computed as

```
usable = max_input_tokens − len(system_prompt) − len(template) − max_completion_tokens
```

with all lengths in tokens of the active tokenizer (D3). The configuration is invalid iff `usable < 512`.

Outcomes:

- `usable = 511` → `InvalidConfigError`, raised before any LLM contact.
- `usable = 512` → valid; single-step summarization is allowed.
- `usable = 513` → valid.

For validation, `usable` is computed on the default or overridden templates rendered with representative placeholder values. The per-request check I1 (B2) remains the hard guarantee for every concrete prompt.

Refinement (2026-12-26, C1-D2 fallout): the scaffolding estimate must be an **upper bound** of what the engine actually sends. It renders the system prompt exactly as the engine does — fold instruction and question included — and uses the longest position word and 4-digit `part`/`total` placeholders. Previously the estimate omitted the fold instruction, so a hard-split chunk of exactly `usable` tokens overshot the budget by a few tokens (latent until the C1-D2 tokenizers made single-span hard splits reachable from well-punctuated inputs). The per-request `ensure_budget` stays the hard guarantee for pathological cases.

## D2. Oversized forced reductions

D2a. **Overloaded chunk at level k+1.** If one summary produced at level k exceeds `usable` by itself, it is treated as an overloaded chunk and re-split (§5.2 step 7): split by sentences into sub-chunks of at most `chunk_size` tokens, without overlap (the text is a single summary; overlap would duplicate its content). A single sentence longer than `chunk_size` is split hard at a token boundary (words may be cut) and a warning is added. Sub-chunks are summarized as level-(k+1) chunks.

D2b. **Forced final fold.** When compression fell below `min_compression_ratio` or the next level would exceed `max_depth`, and the merged text still exceeds `usable`, the input of the final fold is truncated to `usable` tokens from the head, a warning is added, and the final fold proceeds. Deterministic; preserves I1; guarantees termination.

D2c. **Everything else.** Any other code path that would produce a prompt exceeding the budget is a programming error: `BudgetViolationError` with zero sends (I1, B2).

## D3. Tokenizer selection in the base install

Conflict: §7.1 defaults `tokenizer.backend` to `tiktoken`, while §8 lists tiktoken as optional; I1 requires reliable token counting in any installation.

Decision. The default `tokenizer.backend = "auto"` resolves the tokenizer by this ladder:

1. If the tokenizer model (`tokenizer.name`, default: the client model) is available on Hugging Face and `transformers` is installed, its tokenizer is used directly.
2. Otherwise, if the model is a known proprietary / OpenAI-compatible model, `tiktoken` is used with the mapping specified in B2 (e.g. GPT-4.1 family → `o200k_base`, GPT-3.5 / GPT-4 legacy → `cl100k_base`; the full map is a B2 deliverable).
3. Otherwise, `tiktoken` with `cl100k_base` is used and a warning is recorded in `SummaryResult.warnings`.

Explicit overrides: `tokenizer.backend = "hf"` or `"local"` forces tier 1 and raises `InvalidConfigError` if `transformers` is not importable; `"tiktoken"` forces tiers 2–3.

Recorded consequences:

- `tiktoken` becomes a required dependency of the base install (moved from optional in §8). A base install (no `transformers`) skips tier 1 and uses tiers 2–3.
- Token counts differ between tiers, so chunk boundaries, `usable` and progress checks (I2) follow the active tokenizer. The chosen tokenizer is part of the configuration hash in reports and cache keys (B4, E2).
- Tier 3 emits a warning. A silent fall from tier 1 to tier 2 when `transformers` is absent is acceptable: the mapping for known models is exact.

## Acceptance

- D1: outcomes for 511 / 512 / 513 are specified above; config validation raises `InvalidConfigError` for 511 and accepts 512 and 513.
- D2: no request can exceed I1 on any path of D2a/D2b; unit tests live in C1 and C3.
- D3: a base install counts tokens without `transformers`; tier 3 emits exactly one warning per run.
