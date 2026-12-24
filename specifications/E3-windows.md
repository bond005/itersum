# E3: Chunked BERTScore for long outputs

[Русский](E3-windows_ru.md) · PLAN row E3 · Spec v1.4: §7.6 (long-input limit)

Goal: pairs longer than the embedder's 512-token limit are scored by chunking
each side into model-sized pieces with overlap, assembling one embedding matrix
per side, and running the paper's greedy token matching (arxiv 1904.09675) over
the complete token sets — precision/recall/F1 exactly as BERTScore defines them
(`evaluation/windows.py`).

> E3-D1..D4 (window-pair aggregation: 510/460 windows, proportional alignment,
> length-weighted mean of per-pair F1s) are **retired** by E3-D5 and kept here
> as the historical record. The chunked full-matrix scoring replaces them.

## Dependencies

E2 (scorer, config hash, per-pair scoring), E4 (rescale application);
§7.6 long-input paragraph.

## Decisions (E3-D1)

[Historical — the windowed algorithm retired by E3-D5.]

- **Window boundaries.** Each side is tokenized with the scorer's tokenizer (the one BERTScore embeds). Window i of a side of length L spans token positions `[460·i, min(460·i + 510, L))`; text windows are decoded back from the token spans. A side of ≤ 510 tokens has exactly one window. The windowing decision counts tokens *with* special symbols (the same count BERTScorer uses against its 512 limit); the window spans themselves are built from ids without special symbols.
- **Overlap weighting.** The 50-token overlap is credited to the *earlier* window. The novel span of window i is `[460·i + 50·(i > 0), min(460·i + 510, L))`; its weight `w_i = novel_len / L`. Weights sum to 1; every token is counted exactly once; the tail window takes the remaining tokens.
- **Unequal window counts.** With C candidate and R reference windows, align proportionally: candidate window i pairs with reference windows `j ∈ [⌊i·R/C⌋, ⌈(i+1)·R/C⌉)`. Both sides are fully covered by construction (no window is skipped on either side). Pair weight = `w_c_i · w_r_j`, renormalized by the total over the aligned pairs so the aggregate is a convex combination. Equal counts C = R → diagonal pairs (positional alignment assumption).
- **Wiring into E2.** `compute_metrics` routes BERTScore pairs automatically through the windowed scorer when either side exceeds 510 scorer tokens (`windowed=True` by default); `windowed=False` falls back to plain per-pair scoring. Windowed scores cache under a distinct key tag (`bertscore-windowed:510/460`), so plain and windowed numbers never share cache entries.
- **Aggregation.** Final score = `Σ (w_c_i · w_r_j · F1_ij) / Σ (w_c_i · w_r_j)` over the aligned pairs; each pair is scored by the E2 scorer (rescale settings from E2 apply). In the dominant case (long candidate, short reference ≤ 510 tokens) the reference has one window, the renormalizer is 1, and the result is the plain length-weighted mean of per-window F1s.
- **Empty side → 0.0**, never an error (degenerate summaries must not crash an evaluation run).
- **Bypass.** Both sides ≤ 510 tokens → one scorer call on the full texts (identical to unwindowed BERTScore).

## Testable examples

1. 510-token candidate, 100-token reference → one window per side, one scorer call, result = plain F1.
2. 511-token candidate, 100-token reference → candidate windows `[0, 510)` and `[460, 511)` with weights 510/511 and 1/511; both paired with the only reference window; final = `(510·F1₀₀ + F1₁₀) / 511`; the tail token participates (tail coverage).
3. 1200-token candidate, 100-token reference → windows `[0, 510)`, `[460, 970)`, `[920, 1200)` with weights 510/1200, 460/1200, 230/1200; final = `(510a + 460b + 230c) / 1200`. Hand-checked with a stub scorer returning Jaccard over word sets, so every number is recomputable by hand.
4. Equal counts: 600-token candidate (weights 510/600, 90/600) vs 540-token reference (weights 510/540, 30/540) → diagonal pairs (0,0) and (1,1); the final is the renormalized weighted mean; weights of both sides sum to 1.
5. Unequal counts: 3 candidate windows vs 2 reference windows → pairs (0,0), (1,0), (1,1), (2,1) per the interval rule `[⌊i·R/C⌋, ⌈(i+1)·R/C⌉)`; both sides are fully covered; pair weights renormalize to 1.
6. Empty reference → 0.0; empty candidate → 0.0.
7. Aggregation with a scripted pair scorer: the per-pair call list and the weighted sum are verified exactly.

## Acceptance (PLAN E3)

For 510/511/1200-token candidates and a short reference verify tail coverage
and agreement with hand calculations (now DICE-based via one-hot stub
embeddings, examples 1–2 below); the short-pair equivalence (example 6) is the
correctness gate for the chunked path.

## Decision (E3-D5): chunked full-matrix matching (2026-12-25)

- **Principle.** For a pair longer than the embedder limit, each side is
  chunked into model-sized pieces with overlap; every token of the full side
  contributes exactly one embedding row (overlap tokens take the row from the
  most central chunk). The two full token-embedding matrices are then scored
  with the paper's greedy matching: precision = mean over candidate tokens of
  the max cosine to a reference token; recall = the symmetric mean over
  reference tokens; F1 = 2PR/(P+R). Distant tokens can now match each other and
  no token is double-counted — both defects of the retired windowed algorithm.
- **Chunk geometry.** Content tokens only (no specials). Chunk i of a side of
  length L spans content positions `[460·i, min(460·i + 510, L))`:
  `CHUNK = 510`, `OVERLAP = 50`, stride 460. A side of ≤ 510 tokens is one
  chunk. The routing decision counts tokens *with* specials, as before.
- **Overlap dedup.** Position p covered by several chunks: keep the chunk
  maximizing `min(p − start, end − p)` (distance to the nearer chunk edge);
  ties go to the earliest chunk. Deterministic; every position contributes
  exactly one row.
- **Assembly per side.** Rows in order: `[CLS of chunk 0]` + content positions
  in order (deduped) + `[SEP of the last chunk]`. For a single-chunk side this
  equals `tokenizer.encode(text, add_special_tokens=True)` identically — the
  property that makes the long path exactly equal to the official scorer on
  short pairs.
- **Embedding.** All chunks of a pair are embedded in one batch through
  bert_score's own pipeline (`bert_encode` over the scorer's layer-truncated
  model — the same model `scorer.score` uses; pinned bert-score 0.3.13). The
  assembled matrix contains no padding rows.
- **Matching.** L2-normalize rows; `sim = cand · refᵀ` (float32,
  materialized — our pairs are ≤ a few thousand tokens per side, ≈ 36 MB at
  3k×3k; block-wise maxima are the documented fallback if that ever grows).
  Precision = mean over candidate content rows of the row max; recall = mean
  over reference content rows of the column max; F1 = 2PR/(P+R); NaN → 0.0;
  empty side → 0.0. The CLS/SEP rows stay in the matrix as matching targets
  but carry zero weight in the aggregation — bert_score's idf semantics with
  idf off (its scorer sets `idf[CLS] = idf[SEP] = 0`, every other token 1).
- **Rescale stays outside the long path.** `chunked_bertscore` returns the raw
  F1; the caller applies the configured rescale uniformly to both paths
  (E4-D2). The short path therefore stops relying on bert_score's internal
  rescale as well — one rescale implementation for both.
- **Routing and cache.** `_bertscore_values` routes to the chunked path when
  `max(candidate, reference) > CHUNK`; the cache tag `bertscore-chunked:510/50`
  replaces `bertscore-windowed:510/460`; stale windowed entries are ignored.
- **API.** `windowed_bertscore` is replaced by `chunked_bertscore` (same
  signature pattern: explicit tokenize/decode or the scorer's tokenizer). The
  evaluation extras are pre-release; no external consumers.
- **Known approximation.** For multi-chunk sides the CLS/SEP rows come from the
  first/last chunk (context-limited), not from a whole-text encoding — 2 rows
  out of hundreds; recorded, not modeled.

## Testable examples (E3-D5)

1. Stub embedder with one-hot word embeddings: matching reduces to token
   overlap — the CLS/SEP rows carry zero weight, so
   `P = inter/n`, `R = inter/m`, `F1 = 2·inter/(n+m)` (the plain DICE
   coefficient) — a 1200-token candidate vs a 40-token reference is
   recomputable by hand.
2. 511-token candidate: chunks `[0, 510)` and `[460, 511)`; the tail token 510
   participates (chunk 1); per-position provenance (a provenance-marking stub)
   matches the centrality rule: positions 460–485 keep chunk 0 (tie at 485 →
   chunk 0), 486–510 take chunk 1 (handover at 486).
3. Single-chunk assembly equals `tokenizer.encode(text, add_special_tokens=True)`
   ids exactly.
4. Empty side → 0.0; a scorer without a tokenizer → `InvalidConfigError`.
5. `compute_metrics` routes long pairs through the chunked path and
   `windowed=False` falls back to plain scoring (call tracking via stubs).
6. Equivalence (marked `model`): for pairs with both sides ≤ 510 tokens the
   chunked path reproduces `scorer.score` F1 within 1e-4 for the EN and RU
   default models.

## Data impact (E3-D5)

BERTScore numbers computed with the retired algorithm must be recomputed:
the paired-en deltas (63/150 long pairs), the RU legal-document scores, the
ladder BERTScore column. LLM outputs are cached — a metric-only recompute. The
E4 RU baseline (short sentence pairs) is unaffected; its sha256 and the E2
config hash do not change.
