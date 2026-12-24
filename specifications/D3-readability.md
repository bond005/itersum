# D3: Readability scoring

[Русский](D3-readability_ru.md) · PLAN row D3 · Spec v1.4: §7.4, appendix A

Goal: readability scoring in `scoring/`: EN via `agentlans/deberta-v3-base-readability-v2` (a regression of years of education; smaller is more readable), normalized to [0, 1] by inversion and clipping on the 1–20 scale; RU via a proxy heuristic in `scoring/proxy_ru.py` (mean sentence length, long-word share, lexical diversity) with documented coefficients. The RU proxy never calls the EN model.

## Dependencies

- D2 (the lazy/cached/threaded pattern), C1 (`split_sentences`).
- The EN scorer shares the D2 integration rules: the `transformers` import lives inside the load path, one lazy load, inference in a thread pool, scores cached by SHA-256.
- E7 (later) measures the correlation of the RU proxy with held-out human ratings (Blinova et al., 2022); the protocol is recorded here.

## Decisions (D3-D1)

**EN normalization.** The model outputs `years` (education level); the score is `clip((20 − years) / 19, 0, 1)`: 1 year → 1.0, 20 years → 0.0, out-of-range outputs are clipped. The pipeline is `text-classification` (single-value regression head); the first output's `score` is the years value.

**RU proxy.** Pure function `proxy_readability(text, weights=(0.4, 0.3, 0.3))`:

```
score = 1 − clip(0.4 · min(mean_words_per_sentence / 25, 1)
               + 0.3 · long_word_share
               + 0.3 · (1 − lexical_diversity), 0, 1)
```

- `mean_words_per_sentence`: whitespace tokens per `split_sentences` span, mean over non-empty sentences; 0 for empty input.
- `long_word_share`: share of words longer than 6 characters (per spec §7.4); 0 for empty input.
- `lexical_diversity`: unique words / total words (type-token ratio); 0 for empty input.
- Empty or whitespace-only text scores 0.0.
- The coefficients and the 25-word normalization constant are defaults, documented as a heuristic; E7 validates them against human ratings. Component functions are exported separately for calibration.

**No EN calls for RU.** The proxy imports nothing; a test stubs `transformers` out and the proxy still works.

## Testable examples

1. EN endpoints: fake years 1 → 1.0; 20 → 0.0; 10.5 → 0.5; 0.5 → 1.0 (clipped); 25 → 0.0 (clipped).
2. EN lazy/threaded/cached: construction imports nothing; one load for two scores; the pipeline thread differs from the test thread; same text scores once.
3. RU components: `"Кот. Пёс. Слон."` → mean length 1.0, long share 0.0, diversity 1.0; a repeated 8-character word sentence → long share 1.0, diversity 1/8.
4. RU endpoints: the short-sentence example scores > 0.9; the long-word example scores < 0.5; every score lies in [0, 1].
5. RU empty/whitespace input → 0.0.
6. RU makes no model calls: with `transformers` stubbed to fail, `proxy_readability` still returns a score.
7. Model test (marker `model`): the EN scorer rates a simple sentence strictly higher than a convoluted one.

## Acceptance (PLAN D3)

Hand-check endpoints. Measure correlation with held-out human RU ratings (E7 protocol). Verify no EN model calls for RU.
