# F2: distilled scorers vs. teachers — comparison and publication gate

[Русский](F2-comparison_ru.md) · PLAN row F2 · Spec v1.4: §7.4.1, §8 (extras)

Goal: measure each F1 student against its teacher on the held-out acceptance
set — model size, single-thread CPU throughput, pair agreement and Spearman
correlation — and publish only the models that pass the PLAN F2 thresholds.
HF (transformers) support stays available regardless of publication.

## Dependencies

F1 (students, splits, calibration, metadata), D2/D3 (teachers and their
scoring entry points), A3 (wheel packaging).

## Decisions (F2-D1)

- **Metrics.** Per model, on the acceptance split (never seen in training or
  calibration):
  - *size*: the packaged wheel size and the model directory size, both ≤ 50 MB;
  - *throughput*: single-thread CPU sentences/minute with spaCy batch
    processing (fixed batch size, warmup excluded) ≥ 20 000;
  - *pair accuracy*: agreement between the student's `argmax` and a **fresh**
    Bernoulli draw from the teacher (new draw, seed recorded — never the
    training labels) ≥ teacher self-agreement − 0.05, where teacher
    self-agreement is the agreement of two independent teacher draws
    (the noise floor of the Bernoulli labeling);
  - *Spearman ρ*: between the teacher's `P(positive)` and the student's
    calibrated probability ≥ 0.85.
- **Harness.** `scorers/compare.py`: loads the student (spaCy pipeline +
  calibration) and the teacher (D2/D3 scoring backend), evaluates both on the
  acceptance set, prints the four numbers per model and a PASS/FAIL verdict.
  Teacher self-agreement uses two draws from the teacher probability vector.
- **Environment.** CPU-only, pinned spaCy version from the training venv;
  throughput measured with `spacy.prefer_gpu()` disabled and batch size 64;
  the machine and CPU model are recorded in the report (F2 acceptance says
  "single-thread CPU" — the number is reported as measured, hardware noted).
- **Publication gate.** A model is published to PyPI only when all four
  thresholds pass. A failing model is reported with its numbers and stays
  unpackaged (the library falls back to HF for that scorer). Passing models
  ship under `itersum-scorers-ru` / `itersum-scorers-en` with the F1 metadata
  bundled; HF support in the library is untouched.
- **Report.** `reports/F2-comparison.md` (+ru): one row per model — size,
  throughput, pair accuracy vs teacher self-agreement, ρ, verdict — plus the
  environment record and the model hashes from F1.

## Testable examples

1. Pair accuracy: identical vectors → 1.0; a constant student vs balanced
   teacher → 0.5 in expectation (fixed seed, deterministic).
2. Teacher self-agreement: `P=0.95` gives two draws agreeing ~0.905
   (computed from the formula, seeded).
3. ρ: perfect monotone vectors → 1.0; reversed → −1.0.
4. Verdict logic: numbers at exactly the thresholds pass; one below fails.
5. Size gate: a dummy wheel larger than 50 MB fails the size check.
6. Throughput harness: a fake pipeline with known per-call cost reports the
   expected sentences/min within a tolerance (timing-free test).

## Acceptance (PLAN F2)

Pair accuracy ≥ teacher − 0.05; ρ ≥ 0.85; ≥ 20 000 sentences/min;
≤ 50 MB. Publish passing models separately and retain HF support.
