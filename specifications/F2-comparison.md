# F2: the pairwise judge vs its teachers — acceptance gate

[Русский](F2-comparison_ru.md) · PLAN row F2 · Spec v1.4: §7.4.1, §8 (extras)

Goal: measure the F1 judge `bond005/gte-accepter` against the D2 grammar
teachers on held-out data — ranking agreement, pair judgments, size and
throughput — and record the verdict. The pointwise spaCy thresholds of the
retired pipeline are not reused: the acceptance criteria below are defined
for a pairwise judge.

## Dependencies

F1 (the published model, its holdout), D2 (the grammar teachers as the
reference), G2 (throughput needs of the release).

## Decisions (F2-D1)

- **Metrics**, measured on the held-out acceptance data (never used in
  training):
  - *ranking agreement*: Bradley–Terry ρ between the judge's pair direction
    and the teacher's pool score ordering — the primary quality gate. The
    existing measured values (RU 0.5693, EN 0.7363) are recorded; the gate
    threshold is set by the maintainer before the release decision and
    written here;
  - *holdout pair accuracy*: the RuCoLA holdout accuracy (measured 0.7426)
    and its per-class breakdown — reported;
  - *candidate tournaments*: top-1 accuracy and worst-pick rate at K=4 over
    candidate groups — reported (measured: RU 0.5333 / 0.0699, EN 0.7500 /
    0.0144);
  - *size*: model directory size — measured and reported, no threshold
    (F2-D2); the model ships on the Hugging Face Hub, so the PyPI file cap
    does not apply;
  - *throughput*: single CPU stream, pairs/second (both orders batched) —
    measured and reported against the G2 need (candidate selection for 24
    candidates); the hardware is recorded.
- **Harness.** `scripts/f1_reranker_eval_d22.py` provides the holdout,
  tournaments and the order-sensitivity check; BT-ρ and the tournament
  numbers come from the same evaluation runs recorded in F1. A dedicated
  throughput measurement (CPU-only, batch mode, warmup excluded) lands in the
  F2 report with the machine and CPU model.
- **Verdict.** PASS/FAIL per gate with the measured numbers. The model is
  already published (`bond005/gte-accepter`); a FAIL would trigger a
  re-examination of the judge's role in the pipeline, not a silent
  republish.
- **Report.** `reports/F2-comparison.md` (+ru): ranking agreement, holdout
  accuracy, tournaments, size, throughput, environment record and the model
  hash from F1.

## Retired content

The F2-D1 thresholds of the pointwise spaCy students (pair accuracy ≥
teacher − 0.05, Spearman ρ ≥ 0.85, ≥ 15 000 texts/min, the wheel size gates)
and the `scorers/compare.py` harness were **removed together with the
pointwise pipeline** (F1-D22). Their history stays in git.

## Testable examples

1. BT-ρ: a judge ranking pairs exactly by the teacher's pool scores → 1.0;
   reversed → −1.0; random ranks → ≈ 0 (seeded).
2. Tournament verdicts: K=4 groups with a scripted judge reproduce the
   top-1 and worst-pick formulas.
3. Size and throughput are reported without a verdict; the report always
   carries the hardware record.
4. The order-sensitivity check rejects a fixed-order protocol (the base
   model passes it by accident — F1-D22b).

## Acceptance (PLAN F2)

The judge's ranking agreement, holdout accuracy, tournaments, size and
throughput are measured and reported against the recorded teachers and
hardware; the verdicts are published in the F2 report.
