# E3. BERTScore for long pairs

[Русский](E3-windows_ru.md) · [Plan](PLAN.md)

**Implemented.** `evaluation/windows.py` provides `chunked_bertscore`. Verify equivalence on both models before the full evaluation.

## E3-D5. Matching

With `windowed=True`, [E2](E2-metrics.md) selects this path if either side exceeds 512 tokens including special tokens. Short pairs and `windowed=False` use the standard scorer. Separate cache tag: `bertscore-chunked:510/50`.

1. Split each side into spans `[460i, min(460i+510, L))` of content tokens until the end is covered. Embed both sides in a batch using the scorer’s tokenizer and layer. At position `p` select the span maximizing `min(p-start, end-p)`, earliest on ties.
2. Assemble first CLS, one row per content position in order, last SEP. Drop padding. CLS and SEP have local context and can be matched, with zero weight in averages.
3. Compute all pairwise cosine similarities. Precision averages row maxima over candidate content; recall averages column maxima over reference content. Raw F1 = `2PR/(P+R)`; empty side or NaN → 0. Apply [E4](E4-ru-rescale.md) once in the caller.

## Acceptance

- 510 tokens → one span. 511 → `[0,510)`, `[460,511)`; position 485 belongs to the first, 486 and 510 to the second. 1 200 → three spans and 1 202 assembled rows.
- With distinct one-hot tokens, 40 matching tokens out of 1 200 and 40 give F1 = 80/1 240. Missing tokenizer → `InvalidConfigError`. On short RU and EN pairs the assembled IDs equal the tokenized input and raw F1 agrees with `scorer.score` within 1e-4 (`model` tests).
