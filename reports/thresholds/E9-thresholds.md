# E9: §9.2 acceptance thresholds — controlled evaluation, 2026-12-30/31

[Русский](E9-thresholds_ru.md) · [Protocol](../../specifications/E9-thresholds.md) · [Statistics](../E9-statistics.md) · [Readiness](../E-stage.md)

Runs: EN `full-en-cnn_dailymail`, `full-en-longbench_gov_report`, `full-en-longbench_multi_news`, `full-en-longbench_qmsum`, `full-en-longbook_sum_eng`; RU `full-ru-ru-rest`, `full-ru-ru-fiction`; medical `mimic_repsum_local` (500 examples) with standalone F1-RadGraph in the med-env. Population: documents with R > 1 selected before generation; 203 EN and 100 RU IDs, all succeeded.

| check | status | measured | threshold |
|---|---|---|---|
| ru.rouge-2 | NOT-RUN | - | info: reference >= 0.12 |
| en.rouge-2 | INFO | 0.1472 | info: reference >= 0.15 (GovReport) |
| ru.bertscore-delta | FAIL | 0.0080 | >= baseline + 0.01 |
| en.bertscore-delta | FAIL | 0.0086 | >= baseline + 0.01 |
| rejection | PASS | 0.0000 | <= 0.05 |
| radgraph | PASS | 0.0803 | >= baseline |

Notes. RU ROUGE-2 is NOT-RUN: the RU track has no GovReport task (E9-D1, the row is informational by E9-D2). The BERTScore deltas use the E2 default (`FacebookAI/roberta-large-mnli` L19 EN, `ai-forever/ru-en-RoSBERTa` L20 RU), raw F1, chunked matching (E3-D5), no rescale. Both deltas are positive with CIs that include the +0.01 threshold (EN [+0.0048; +0.0122], RU [+0.0010; +0.0152]) but fail the mean criterion. All 500 MIMIC examples fit the window (max R 0.196), the arms are byte-identical, and the shared F1-RadGraph is 0.0803 — within the published table 19 range (0.059–0.093).
