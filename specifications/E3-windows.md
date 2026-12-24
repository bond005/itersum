# E3: Windowed BERTScore for long outputs

[Русский](E3-windows_ru.md) · PLAN row E3 · Spec v1.4: §7.6 (long-input limit)

Goal: summaries longer than the embedder's 512-token limit are scored by segmenting both sides into 510-token windows with stride 460 (overlap 50), scoring window pairs and aggregating a length-weighted F1 (`evaluation/windows.py`). The unequal-window alignment and the overlap weighting are specified here before coding, as PLAN E3 requires.

## Dependencies

E2 (scorer, config hash, per-pair scoring); §7.6 long-input paragraph.

## Decisions (E3-D1)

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

For 510/511/1200-token candidates and a short reference verify tail coverage and agreement with hand calculations.
