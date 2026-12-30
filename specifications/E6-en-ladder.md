# E6. English evaluation

[Русский](E6-en-ladder_ru.md) · [Plan](PLAN.md)

**Measured.** Controlled runs complete: 203 IDs (50/20/15/15 plus all 103 books), 0 failures; the results feed [E9](../reports/E9-statistics.md). QMSum question delivery verified on real inputs.

## E6-D1, E6-D2. Allocation

| Task | Rows | Use |
|---|---:|---|
| `cnn_dailymail` | 50 | News |
| `longbench_gov_report` | 20 | Official reports, [E9](E9-thresholds.md) ROUGE-2 |
| `longbench_multi_news` | 15 | Multiple sources |
| `longbench_qmsum` | 15 | Query-focused summaries |
| `longbook_sum_eng` | 103 | Full InfiniteBench split |

`scripts/run_en_ladder.py` runs the native tasks via [E5](E5-lm-eval.md) and provides matching IDs for [E1](E1-paired.md). Record the selection procedure (canonical indices or seeded selection, seed 42). Include each book row once. Preserve all 103 for native results and group by source text for the 102-book sensitivity analysis. Exclude `scrolls_govreport`. Report native limits, stops, capped answers, failures and separate [E2](E2-metrics.md) metrics per task.

## E6-D3. Provenance and acceptance

The current runner samples 50 books and adds a separate full pass with `--include-ultra`. Before acceptance, select the full split exactly once, align `LADDER_DATASETS` with the three active sources (CNN/DailyMail, LongBench, InfiniteBench), and verify the native QMSum inputs and the E1 prefix independently. The 15 QMSum sample scores alone cannot establish delivery of the question. Confirm both arms see it even when the transcript exceeds the budget.

Check `data/ladder_config.json` against the loaded revisions. `scripts/prepare_longbook_data.py` converts pinned `longbook_sum_eng.jsonl` to Parquet for `longbook_sum_eng.yaml`. Record source, revision and both SHA-256 values in `data/ladder-data/infinitebench/meta.json`. A missing or mismatched revision, hash or split stops the run. Expect 203 IDs, 406 arm rows including failures; a repeated source does not create an independent bootstrap unit.
