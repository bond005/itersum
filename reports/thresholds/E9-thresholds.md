# E9: §9.2 acceptance thresholds

Generated: 2026-12-25. Numbers assembled from the E1/E6/E7 artifacts
(`reports/thresholds/inputs.json`); BERTScore everywhere is the E3-D5 chunked
full-matrix matching; RU ROUGE is computed with the Russian Snowball stemmer
(E2-D3). Per E9-D2 the ROUGE rows are informational: the release verdict is
decided by the semantic gates only (BERTScore deltas, rejection, RadGraph).

## Pass/fail matrix

| check | status | measured | threshold |
|---|---|---|---|
| ru.rouge-2 | INFO | 0.0984 | info: reference >= 0.12 |
| en.rouge-2 | INFO | 0.1961 | info: reference >= 0.15 (GovReport) |
| ru.bertscore-delta | FAIL | 0.0027 | >= baseline + 0.01 |
| en.bertscore-delta | PASS | 0.0112 | >= baseline + 0.01 |
| rejection | NOT-RUN | - | <= 0.05 |
| radgraph | BLOCKED | - | >= baseline |

## Measured numbers

### EN ladder (E6, qwen endpoint, `config_en_qwen.json`)

| task | n | rouge-1 | rouge-2 | rouge-l | bertscore | native score |
|---|---|---|---|---|---|---|
| cnn_dailymail | 50 | 0.2599 | 0.0926 | 0.1838 | 0.7499 | 0.1779 |
| longbench_gov_report | 20 | 0.4886 | 0.1961 | 0.2436 | 0.7868 | 0.3396 |
| longbench_multi_news | 15 | 0.4067 | 0.1217 | 0.1889 | 0.7576 | 0.2609 |
| longbench_qmsum | 15 | 0.2942 | 0.0642 | 0.1912 | 0.7413 | 0.2100 |
| longbook_sum_eng | 50 | 0.4609 | 0.1087 | 0.1734 | 0.7623 | 0.3115 |

Native scores are lm-eval's per-task metrics (never averaged with `ours.*`).
Dataset revisions pinned in `data/ladder_config.json`.

### EN paired (E1 discriminative subset, 59 of 150 pairs)

Documents where the truncated single-pass baseline and itersum differ (the
other 91 pairs collapse by construction — the document fits the `usable`
payload). Metrics over the same documents for both arms:

| arm | rouge-2 | bertscore |
|---|---|---|
| baseline (first usable tokens) | — | 0.7418 |
| itersum | 0.0887 | 0.7530 |
| delta | — | +0.0112 |

### RU track (E7, meno endpoint, `config_ru_meno.json`)

20 legal documents (20–80k tokens, official sources; human-adjudicated
references). The 50 Gazeta articles collapse by construction (≤ 2.6k tokens
fit `usable`), so the RU E1 comparison is the legal subset only.

| arm | rouge-2 | bertscore |
|---|---|---|
| baseline (first usable tokens) | — | 0.7574 |
| itersum | 0.0984 | 0.7601 |
| delta | — | +0.0027 |

RU ROUGE uses the Cyrillic-preserving tokenizer **with the Russian Snowball
stemmer** (E2-D3; before stemming the legal-docs ROUGE-2 was 0.0611 — the
stemmed number is the honest one for an inflected language). The legal
references are strongly abstractive human summaries, which keeps lexical
overlap low regardless of stemming.

## Not measured

- **rejection share — NOT-RUN.** The `rejected_candidates` / `accepted_candidates`
  usage counters landed in the engine after the E1/E6/E7 runs were launched;
  the run artifacts do not carry the counts. The check runs against the next
  data pass (the counters are exercised by the offline suite).
- **radgraph — BLOCKED.** `mimic_repsum` did not run: no PhysioNet DUA and
  the Hub mirror is an unauthorized redistribution (E8 §1). The four
  unrestricted medical tasks are not part of any table-13 row.

## Verdict

The only failing semantic gate is **ru.bertscore-delta**: +0.0027 over the
truncated-head baseline (needs +0.01). EN passes (+0.0112). ROUGE rows are
informational per E9-D2 — RU 0.0984 (stemmed) and EN 0.1961 are shown for
the record. Rejection and RadGraph remain NOT-RUN / BLOCKED as recorded.
