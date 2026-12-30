# E7. Russian evaluation

[Русский](E7-ru-corpus_ru.md) · [Plan](PLAN.md)

**Measured.** Controlled runs complete: 100 IDs (Gazeta 50, legal 20, [fiction](../reports/ru-fiction.md) 30), 0 failures; results feed [E9](../reports/E9-statistics.md).

## E7-D1. Selection

Use `cl100k_base` for corpus selection and the configured generation tokenizer for [E9](E9-thresholds.md). Record IDs and revisions. Exclude D3 calibration texts.

- `IlyaGusev/gazeta`: first 50 qualifying articles in the fixed stream (seed 42, ≥2 000 tokens); freeze IDs in `data/gazeta_sample.meta.json`. Use editorial summaries (`reference` or `summary`).
- `data/ru-corpus/legal/`: 20 official legal texts of 20 000–80 000 tokens each. Record URL, date, document type and rights. Require two independent factual abstracts and one adjudicated final reference per ID, each ≤350 words, with annotator IDs.

## E7-D3, E7-D4. Fiction

Freeze 30 distinct complete public-domain works from Russian Wikisource before scoring. Record selection across authors, periods, lengths and narrative structures, edition, URL, revision, date and rights in `data/ru-corpus/fiction/`. Check Russian Wikipedia plot references for completeness, attribution and CC BY-SA terms. Both methods use the same recorded RU `extra_prompts` for chronological plot retelling without commentary or book-specific hints. Report this task separately.

## E7-D2, E7-D5, E7-D6. Checks and evaluation

`scripts/run_ru_eval.py` validates manifests and [E2](E2-metrics.md) preprocessing before [E1](E1-paired.md). `Мама мыла раму.` / `мама мыла раму!!!` must give ROUGE-1 = 1. Stop on failure, duplicate ID, incomplete annotation, invalid length, missing provenance or calibration overlap; identify the offending ID where applicable. Expect 100 IDs and 200 arm rows including failures. Export full-precision data for [E9](E9-thresholds.md) and a bilingual `E7-ru-evaluation` report.
