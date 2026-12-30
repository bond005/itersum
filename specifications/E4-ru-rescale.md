# E4. BERTScore rescaling

[Русский](E4-ru-rescale_ru.md) · [Plan](PLAN.md)

**Verified.** RU baseline and six control pairs: [validation report](../reports/E4-ru-rescale.md).

## E4-D1. Baseline

`scripts/generate_ru_baseline.py` calls `evaluation/baselines.py::generate_ru_baseline` for 100 000 independent random sentence pairs each from Gazeta and Russian Wikipedia, with a fixed seed and [E2](E2-metrics.md) RU L20. Bundle `data/bertscore_baseline_ru.json` in `itersum.evaluation`: mean, standard deviation, count, seed, corpus revisions, sampling procedure, timestamp and configuration hash. Record file SHA-256 in reports using it and in the metric hash.

## E4-D2. Application and acceptance

Construct `BERTScorer` without baseline arguments. For `rescale_with_baseline=True`, [E2](E2-metrics.md) applies `(F1-b)/(1-b)` to standard and [E3](E3-windows.md) scores. RU uses the bundled mean; EN uses the official F1 value for the configured layer. Explicit `baseline_path` takes priority (RU JSON, EN layer table). A missing RU file raises `FileNotFoundError` with generation instructions. Reject unavailable EN values.

For `b=0.6`, 0.8 → 0.5 and 1 → 1. Changing file contents changes the hash. `scripts/test_bertscore_ru.py` must report both hashes and scores for two pairs per class at L20 and L23. Require mean identical > paraphrase > unrelated at each layer. A live rescale test checks identical F1 ≈ 1 and a lower paraphrase score than raw.
