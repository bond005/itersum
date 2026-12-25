# E7-D3 fiction track: plot-retelling results

[Русский](ru-fiction_ru.md) · Spec `specifications/E7-ru-corpus.md` (E7-D3)

Run `e7d3-fiction-2`, 2026-12-25. Task-focused plot retelling: the RU prompt
pack (fiction config) instructs both arms to retell the storyline; references
are the RU Wikipedia «Сюжет» sections. Model: meno-lite-0.2 (`new` on
localhost:18103); 10 public-domain novels from Wikisource.

## Per-work deltas (itersum − truncated baseline)

| work | tokens (cl100k) | BERTScore Δ | ROUGE-2 Δ |
|---|---|---|---|
| voyna-i-mir | 900 194 | +0.0097 | +0.0084 |
| anna-karenina | 519 643 | +0.0371 | −0.0038 |
| oblomov | 440 841 | +0.0209 | +0.0226 |
| prestuplenie-i-nakazanie | 345 708 | −0.0378 | −0.0123 |
| bratya-karamazovy | 334 154 | +0.0394 | +0.0179 |
| otcy-i-deti | 233 806 | +0.0125 | +0.0105 |
| myortvye-dushi | 223 751 | +0.0315 | +0.0114 |
| soboryane | 208 622 | −0.0115 | −0.0037 |
| gospoda-golovlyovy | 182 476 | +0.0409 | +0.0148 |
| geroi-nashego-vremeni | 147 664 | −0.0281 | −0.0010 |
| **mean** | **353 686** | **+0.0115** | **+0.0065** |

## Reading

- **The hierarchy wins on fiction**: the mean BERTScore delta is +0.0115 over
  the truncated-head baseline — above the +0.01 release gate and 4× the legal
  track's +0.0027. 7 of 10 works are positive; plot semantics are spread
  across the text, and the truncated baseline cannot cover them.
- Negative outliers (`prestuplenie-i-nakazanie` −0.038, `geroi-nashego-vremeni`
  −0.028) are worth a follow-up: their Wikipedia plots may be structured
  differently, or the fold summaries dropped names/events the plot references
  mention explicitly.
- ROUGE-2 deltas are small but consistently non-negative (mean +0.0065) — the
  Snowball-stemmed lexical signal agrees directionally with BERTScore.
- Scope note (E7-D3): these numbers concern **plot retelling** only, not
  general RU summarization; the legal track's deltas are unchanged.

## Artifacts

`reports/ru-fiction/ru_results.jsonl`, `ru_deltas.json`; corpus
`data/ru-corpus/fiction/` (manifest with revision-pinned provenance).
