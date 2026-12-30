# E1. EN sample, 2026-12-29

[Русский](E1-paired_ru.md)

[E6](E6-en-ladder.md) · [E9](thresholds/E9-thresholds.md) · [Per-ID deltas](paired/paired_report.md)

`Qwen2.5-7B-Instruct`, port 18207, N=1, temperature 0, context 16 384, answer cap 512. All 150 pairs completed. Approximate means from rounded per-ID differences (`itersum` minus prefix):

| Task | IDs | Δ ROUGE-1 | Δ ROUGE-2 | Δ ROUGE-L | Δ BERTScore |
|---|---:|---:|---:|---:|---:|
| cnn_dailymail | 50 | 0 | 0 | 0 | 0 |
| longbench_gov_report | 20 | −0.0137 | −0.0096 | −0.0089 | −0.0013 |
| longbench_multi_news | 15 | 0 | 0 | 0 | 0 |
| longbench_qmsum | 15 | −0.0090 | −0.0011 | −0.0093 | −0.0011 |
| longbook_sum_eng | 50 | +0.1068 | +0.0251 | +0.0367 | +0.0112 |

Mean BERTScore gain: +0.0035 over 150 IDs, +0.0088 over the 59 with multiple `itersum` completions (`requests + cache_hits > 1`). This diagnostic proxy cannot select the E9-D3 population. For QMSum IDs 2, 6, 7, 10 and 12 the truncated input omits the query. Re-evaluate both arms under E5-D6.
