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
  - *size*: the packaged wheel size and the model directory size —
    measured and reported (F2-D2), no threshold;
  - *throughput*: single-thread CPU **texts/minute** with spaCy batch
    processing (fixed batch size, warmup excluded) — whole candidate texts
    per the F1-D4-R1 contract — ≥ 15 000 (F2-D3);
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
- **Publication gate.** A model is published only when the quality and
  throughput thresholds pass. A failing model is reported with its numbers
  and stays unpackaged (the library falls back to HF for that scorer).
  Size selects the distribution channel (F2-D2). Passing models ship under
  `itersum-scorers-ru` / `itersum-scorers-en` with the F1 metadata bundled;
  HF support in the library is untouched.
- **Report.** `reports/F2-comparison.md` (+ru): one row per model — size,
  throughput, pair accuracy vs teacher self-agreement, ρ, verdict — plus the
  environment record and the model hashes from F1.

## Decision (F2-D2): the size gate becomes measured-and-reported (2026-12-26)

- **Revision.** The ≤50 MB cap of F2-D1 is retired. Rationale (developer's
  decision, recorded): the library scores on ordinary machines, not
  embedded targets — a few hundred MB of RAM is unproblematic even on weak
  laptops — and spaCy's pretrained static vectors (the "vectors" model tier)
  are battle-tested, whereas training own floret tables on the distillation
  corpora is a research step with uncertain payoff. Size is therefore
  **measured and reported** per model (wheel and model directory), not a
  pass/fail threshold.
- **Distribution channel.** PyPI enforces a hard 100 MB per-file limit:
  larger wheels cannot be published there (this is why spaCy itself
  distributes `lg` via GitHub releases, not PyPI). Models ≤100 MB publish
  on PyPI; larger models publish as GitHub-release / Hugging Face artifacts
  carrying the same F1 metadata bundle. The channel is recorded in the F2
  report.
- **What stays gated.** Pair accuracy, Spearman ρ and throughput keep their
  F2 thresholds. Load time and the RAM footprint of the packaged model are
  measured and reported in the F2/G2 reports.

## Decision (F2-D3): the throughput gate counts whole texts (2026-12-26)

- **Revision.** The ≥20 000 sentences/min gate was written for per-sentence
  scoring. The F1-D4-R1 contract scores whole candidate texts, so the gate
  now counts **texts/min** with a new threshold **≥ 15 000** (developer's
  decision, recorded). Measured: ~18.8k texts/min on the balanced acceptance
  mix (average text ≈ 165 words ≈ 15 sentences — about 280k
  sentence-equivalents/min). The threshold keeps a >100× margin over the
  G2 need (24 candidates in ≤10 s = 144 texts/min).

## Testable examples

1. Pair accuracy: identical vectors → 1.0; a constant student vs balanced
   teacher → 0.5 in expectation (fixed seed, deterministic).
2. Teacher self-agreement: `P=0.95` gives two draws agreeing ~0.905
   (computed from the formula, seeded).
3. ρ: perfect monotone vectors → 1.0; reversed → −1.0.
4. Verdict logic: numbers at exactly the thresholds pass; one below fails.
5. Size reporting: the harness records wheel and model-directory sizes with
   no pass/fail verdict; the sizes feed the channel choice (≤100 MB → PyPI,
   larger → GitHub release / HF artifact).
6. Throughput harness: a fake pipeline with known per-call cost reports the
   expected sentences/min within a tolerance (timing-free test).

## Acceptance (PLAN F2)

Pair accuracy ≥ teacher − 0.05; ρ ≥ 0.85; ≥ 15 000 texts/min (F2-D3); size
measured and reported, the channel per F2-D2. Publish passing models
separately and retain HF support.
