# E8. Medical evaluation

[Русский](E8-medical_ru.md) · [Plan](PLAN.md)

**Measured.** All five tasks have results, including `mimic_repsum_local` (500 examples) with a standalone F1-RadGraph 0.0803 in the med-env ([report](../reports/E8-medical.md)). Every MIMIC example fits the window (max R 0.196); the arms are byte-identical.

## E8-D1. Access and outputs

**Pending for the controlled run.** The maintainer supports including this task. The operator must record the source, applicable terms, environment, publication scope and outcome in the E8 report. The CLI sets `permission_verified` from `--allow-mimic`; the operator supplies that attestation. An omitted flag or `medical_blocked=false` alone proves nothing about access. Until review, RadGraph is `NOT-RUN`. A documented negative or inconclusive check gives `BLOCKED` with a reason. After approval run both arms; a missing result remains `NOT-RUN` and cannot close E.

Before access, document the applicable terms for [MIMIC-III](https://physionet.org/content/mimiciii/1.4/) and [the task dataset](https://huggingface.co/datasets/dmacres/mimiciii-hospitalcourse-meta), allowed environment and publication scope. `scripts/run_med_eval.py` requires an affirmative access check and `--allow-mimic`. Missing or inconclusive permission → `BLOCKED` for this task only, no download. Keep records, predictions, caches and ID lists in approved storage; publish aggregates only.

## E8-D2. MIMIC-III

With `[med-eval]` and [E5](E5-lm-eval.md), verify the pinned task’s input and target extraction, absence of target leakage, lengths relative to `usable` and local RadGraph scoring on a pilot. Sample 500 distinct examples without replacement from `test` (5 356 of 35 705 across splits). Freeze seed and IDs before generation; both [E1](E1-paired.md) arms use the same sample. Decide on the full test split from pilot cost. If most examples fit, report that fraction and isolate any reduced-window experiment.

## E8-D3. Acceptance

Run one task at a time. Preserve native BLEU, ROUGE, BLEURT, BERTScore and F1-RadGraph where available, and separate [E2](E2-metrics.md) scores. Report missing counts by metric, comparable pairs and [E9](E9-thresholds.md) verdict. Use [Arias-Duart et al., table 19](https://arxiv.org/pdf/2502.06666v1) only for compatible protocols. Tests: denied access → zero downloads; same seed → same 500 IDs; one missing score → one omission, no zero substitution.
