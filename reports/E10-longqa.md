# E10. Long-context multihop QA — results

[Русский](E10-longqa_ru.md) · Protocol: `specifications/E10-longqa.md` · PLAN row E10

**Run completed 2026-12-30/31.** Sources were verified before generation (the
inventory below); both languages, three windows (16k/4k, plus 2k for RU), all
native metrics reported verbatim.

## Sources

| Task | Rows | Verified |
|---|---:|---|
| `longbench_2wikimqa` | 200 | LongBench `944462f8…`, native qa_f1 |
| `longbench_hotpotqa` | 200 | LongBench `944462f8…`, native qa_f1 |
| `longbench_musique` | 200 | LongBench `944462f8…`, native qa_f1 |
| `ru_2wikimultihopqa` | 900 | LIBRA (MIT card), datasets-server parquet |
| `librusec_mhqa` | 384 | LIBRA (MIT card), shallow tier (contexts ≈3k tokens) |

The harness limited the three LongBench tasks to 200 rows each (the installed
harness's default per-task sampling of the pinned split — recorded, not a
selection we made). LIBRA ran its full test splits. Native caps of 32 tokens
were raised to the 64-token config floor (B1) — deviation recorded in E10-D1.

## Native results (harness, 16k configuration)

| Task | Native metric | Value |
|---|---:|---:|
| longbench_2wikimqa | qa_f1 | 0.341 ± 0.031 |
| longbench_hotpotqa | qa_f1 | 0.336 ± 0.030 |
| longbench_musique | qa_f1 | 0.082 ± 0.014 |
| ru_2wikimultihopqa | EM / token F1 | 0.283 / 0.398 |
| librusec_mhqa | EM / token F1 | 0.146 / 0.310 |

## Paired comparison (prefix vs hierarchy, per window)

Token F1 (EM in parentheses), same IDs and questions, both arms with the
question rendered into every prompt.

| Language | Window | n | Prefix F1 | Hierarchy F1 | Δ F1 |
|---|---:|---:|---:|---:|---:|
| EN | 16k | 600 | 0.266 (EM 0.190) | 0.239 (EM 0.172) | −0.027 |
| EN | 4k | 600 | 0.194 (EM 0.132) | 0.060 (EM 0.008) | −0.134 |
| RU | 16k | 1284 | 0.412 (EM 0.283) | 0.400 (EM 0.273) | −0.012 |
| RU | 4k | 1248 | 0.373 (EM 0.245) | 0.337 (EM 0.211) | −0.036 |
| RU | 2k | 1284 | 0.274 (EM 0.175) | 0.276 (EM 0.174) | +0.002 |

Missing answers: 0 (every registered example produced an answer; the QA
prompts instruct an explicit insufficient-evidence answer rather than a blank).

## Findings

1. **The hierarchy does not yet recover multihop evidence.** At every window
   where truncation actually removes content (4k), the hierarchy scores below
   the prefix; at 16k it slightly hurts tasks whose contexts nearly fit the
   window. `Recovery` is not computable: the numerator is negative while the
   denominator is positive.
2. The failure mode is visible in the answers: folds drop names, dates and
   numbers — the linking facts multihop QA needs. The leaf instruction
   "extract facts relevant to the question" squeezes evidence through the
   window twice.
3. The QA protocol itself worked end to end: the question reaches every fold
   (verified on the pilots), both languages ran, native metrics are preserved,
   and the 2k diagnostic window shows parity — the smallest window leaves so
   little in the prefix that folding no longer hurts relative to it.
4. This is the main algorithmic finding of stage E and the first hypothesis
   for G1: QA-specific leaf prompts that keep candidate facts (names, dates,
   relations) instead of compressing to the window.

## Artifacts

Runs under `reports/runs/full-e10-{en,ru}-{16k,4k,2k}` and
`full/e10-{en,ru}-harness` (local, gitignored); native results and samples in
the harness artifacts. The report numbers above are reproducible from the
paired rows with `itersum.evaluation.tasks.utils.process_results_qa_em_f1`.
