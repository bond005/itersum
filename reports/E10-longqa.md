# E10. Long-context multihop QA — source inventory

[Русский](E10-longqa_ru.md) · Protocol: `specifications/E10-longqa.md` · PLAN row E10

**Required run, not started.** This inventory is written before generation
(E10-D1). No QA configs, no runs, no results yet.

## Verified RU sources (LIBRA)

Dataset: `ai-forever/LIBRA` (MIT per the dataset card; the per-config license
fields are empty — recorded). Loaded through the datasets-server parquet
export, no loader scripts. Test splits only; sampled 30 rows per config on
2026-12-30 for the token statistics (cl100k_base via `gpt-4o-mini`).

| Config | Rows | Context tokens (min/median/max) | Question tokens | Answer field |
|---|---:|---:|---:|---|
| `ru_2wikimultihopqa` | 900 | 4 894 / 6 127 / 7 873 | 14–62 | `positive_outputs` (list) |
| `librusec_mhqa` | 384 | 3 047 / 3 069 / 3 101 | 10–39 | `positive_outputs` (list) |

Both configs: `context` = concatenated fragments (the `ru_2wikimultihopqa`
context starts with `Отрывок 1:`/`Отрывок 2:` markers); `input` = question;
`length` = the tier label (`8k`); `librusec_mhqa` adds `fragment_num`.

Eligibility decisions:

- `ru_2wikimultihopqa` — **eligible**: 900 rows, contexts above the 4 096
  window and below the 16 384 one, so the two-window protocol (E10-D1)
  compares prefix vs hierarchy at 4k and a full-context pass at 16k.
- `librusec_mhqa` — **eligible as a depth tier**: 384 rows, contexts ≈3k
  tokens fit the 16k window and mostly the 4k window; the hierarchy is
  exercised at the optional 2 048 diagnostic window. Recorded honestly as a
  shallow tier.
- `ru_babilong_qa1..qa5` (879/773/723/805/885 rows) — **optional diagnostic
  tier**, not selected yet.

Verified example (`ru_2wikimultihopqa`):

- Question: `Кто была мать женщины, которая стала женой младшего сына Матильды Глейбергской и Рудольфа I?`
- Answer: `Удилхильда Гаммертингенская`

## EN sources (LongBench, already pinned)

`Xnhyacinth/LongBench` revision `944462f8d7475c8c153be22f890a299fe30254ee`
(`data/ladder_config.json`); native lm-eval tasks `2wikimqa`, `hotpotqa`,
`musique` with their native EM/F1. Comparability tier: contexts mostly fit
16 384; the 4 096 window forces the hierarchy.

## Remaining before generation

1. Local task YAMLs for the two LIBRA configs (parquet builder, the E6
   longbook pattern) with token-F1/EM over `positive_outputs`.
2. Register the QA parsers/separators in `ItersumLM` for all five tasks.
3. `data/config_en_qwen_qa.json` and `data/config_ru_meno_qa.json` with
   provenance.
4. Pilot both windows on both languages (E10-D1); `E10-D2` stays optional.
