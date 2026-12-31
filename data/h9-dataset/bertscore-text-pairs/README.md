---
annotations_creators:
- machine-generated
language:
- en
- ru
license: mit
pretty_name: bertscore-text-pairs — configuration-selection pairs for BERTScore (RU, EN)
size_categories:
- 1K<n<10K
source_datasets:
- extended|IlyaGusev/gazeta
- extended|merionum/ru_paraphraser
- extended|concretejungles/cola-paraphrased
task_categories:
- text-generation
task_ids:
- evaluation
configs:
- config_name: ru
  default: true
  data_files:
  - split: selection
    path: ru/selection-*.parquet
  - split: holdout
    path: ru/holdout-*.parquet
- config_name: en
  data_files:
  - split: selection
    path: en/selection-*.parquet
  - split: holdout
    path: en/holdout-*.parquet
---

# bertscore-text-pairs

Pairs of texts with LLM-as-judge labels for selecting a BERTScore
configuration: which encoder, layer and context limit best agree with the
judges' coverage (`S`) and factual-precision (`F`) estimates. This is the
public, license-clean release of the H9 study data of the
[itersum](https://github.com/bond005/itersum) project (see
`reports/H9-gte-bertscore.md`); only MIT-clean texts are published.

Each row is a triple (document `D`, candidate `C`, reference `R`):
BERTScore compares `C` with `R`; the judges see `D` and `C` only. Labels are
machine-generated draws of two judge models (GLM-5.3-Flash and, on the
holdout, Mistral-Small-4) via pinned Ragas 0.4.4 prompts: `S` — the fraction
of affirmative answers to questions derived from `D` (Summarization Score,
coeff=0); `F` — the fraction of `C`'s claims supported by `D` (Factual
Correctness, precision); `H = 2·S·F/(S+F)` (0 for two valid zeros). No human
ratings were used.

## Columns

`doc_id`, `lang`, `split` (selection/holdout), `source_dataset`, `license`,
`cand_id` (candidate builder), `generator` (builder or generation model),
`document`/`reference`/`candidate`, SHA-256 hashes of all three texts,
`s`/`f`/`h` (GLM judge) and `s_mistral`/`f_mistral`/`h_mistral` (Mistral,
holdout only), `n_questions`, `n_claims`, `status`/`reason` (missing labels),
`settings_hash` (judge configuration identity), `gte_cand_tokens`,
`gte_ref_tokens` (GTE tokenizer, specials included), `bucket` (≤512 /
513-8192 / >8192 by the maximum GTE side), and the frozen-variant raw F1
scores `f1_legacy`, `f1_gte512_L`, `f1_gte8192_L` (GTE at the frozen layer 1).

## Sources and licenses (per row)

- `IlyaGusev/gazeta` — MIT (RU summarization documents and candidates);
- `merionum/ru_paraphraser` — MIT (RU paraphrase units, class 1/-1);
- `concretejungles/cola-paraphrased` — MIT (EN paraphrase units, label=1);
- Qwen3-8B-generated paraphrase/antonym candidates of MIT texts — derivatives
  of MIT sources.

Rows based on Multi-News, PAWS and QQP were used in the study but are not
included in this release (their licenses do not permit redistribution); the
full study statistics are in the itersum report.

## Study verdict

With the frozen layer L1, the holdout comparison (paired 95% bootstrap
intervals of the correlation difference, 2000 document resamples, seed 42)
is negative: EN primary group −0.82 [−0.95, −0.73] (GLM) and −0.89
[−1.04, −0.76] (Mistral) versus the E2/E3 legacy models; short-pair
noninferiority and the long-context claim also fail. **The E2/E3 defaults
(RoSBERTa-L20 for RU, RoBERTa-MNLI-L19 for EN) remain the recommended
configuration.** Reproduce the tables with
`python scripts/h9_analyze_pilot.py` / `scripts/h9_power.py` from the itersum
repository.

## Limitations

- Labels are agreement with model judges, not human quality judgments.
- Raw cosine F1 (uniform weights) is compressed: the judge `H` spans [0, 1]
  while the metric stays in ≈[0.71, 1.0] on these pairs.
- The EN split of this release contains paraphrase units only (its
  summarization sources are not redistributable).

## Citation

The protocol and full measurements: `reports/H9-gte-bertscore.md` in
https://github.com/bond005/itersum (Apache-2.0).
