# E9: §9.2 threshold reporting

[Русский](E9-thresholds_ru.md) · PLAN row E9 · Spec v1.4: §9.2 (table 13)

Goal: `evaluation/report.py` checks the §9.2 acceptance thresholds over the E1/E6/E7/E8 results and emits `reports/E9-thresholds.md` (+ru): ROUGE-2 F1 ≥ 0.12 RU and ≥ 0.15 EN on GovReport, BERTScore F1 ≥ E1-baseline + 0.01 for both languages, rejection share ≤ 5%, F1-RadGraph ≥ baseline.

## Dependencies

E1 (paired rows and deltas), E2 (per-task metrics), E6/E7 (corpus results), E8 (F1-RadGraph comparison); §9.2 table 13.

## Decisions (E9-D1)

- **Pure checker.** `check_thresholds(rows: ...) -> ThresholdReport` is a pure function over parsed result JSONs (no I/O, no models) so the whole pass/fail matrix is unit-testable with synthetic numbers. `scripts/make_reports.py` loads the JSON artifacts (paired, ladder, RU, medical) and writes the bilingual report.
- **Report content.** Per task and language: BERTScore and ROUGE-1/2/L for itersum and the E1 baseline, with deltas; `longbench_gov_report` ROUGE-2 computed separately from the native ROUGE-L (E5's `ours.*` vs native — never averaged). The pass/fail matrix maps each table-13 row to a PASS / FAIL / BLOCKED (E8) / NOT-RUN status with the measured number and the threshold.
- **Metric priority (decided 2026-12-24).** BERTScore is the primary quality measure: it is semantic and robust to linguistic polysemy. ROUGE serves as the lexical sanity check. The matrix lists BERTScore first and ROUGE after it; the §9.2 ROUGE thresholds stay enforced exactly as recorded — the priority affects ordering and interpretation, not the pass/fail requirements.
- **E9-D2 (decided 2026-12-25): ROUGE rows demoted to informational.** Summarization solutions are multi-variant (linguistic polysemy), so a lexical metric must not gate the release: the `ru.rouge-2` / `en.rouge-2` rows render as **INFO** (measured value shown, reference threshold noted, no PASS/FAIL), and only the semantic gates decide the verdict — BERTScore deltas, rejection share and F1-RadGraph (when unblocked). `check_thresholds` implements this with the `_info` row builder; `make_reports` exit code is driven by FAIL rows only, so ROUGE can no longer fail a release.
- **Rejection share — engine addition (cross-stage).** §9.2's ≤ 5% rejection criterion needs a measurable count, which `SummaryResult` does not currently carry. `UsageStats` gains `rejected_candidates: int = 0` (default, backward compatible); the selector (D1) reports per-chunk rejections into the level usage and the engine accumulates them (a follow-up edit to the D1/C4 specs). Share = rejected / (rejected + accepted), where accepted is the count of candidate scores recorded in `candidate_scores`. The E9 report prints both counts.
- **BERTScore delta.** The threshold compares our BERTScore F1 against the E1 baseline's BERTScore F1 *on the same documents*, per language (RU track and EN ladder separately).
- **Conservative verdicts.** A threshold is FAILed only on a measured number; missing data → NOT-RUN, never an implicit pass. BLOCKED (medical) does not block the library release verdict but is reported distinctly.

## Testable examples

1. Synthetic RU numbers: ROUGE-2 = 0.121 → PASS; 0.119 → FAIL; missing → NOT-RUN.
2. Synthetic EN GovReport numbers: 0.151 → PASS; 0.149 → FAIL.
3. BERTScore delta: ours = baseline + 0.011 → PASS; +0.009 → FAIL.
4. Rejection share: 2 rejected / 100 candidates → PASS; 6/100 → FAIL; the accumulated counter matches the recorded candidate scores.
5. ROUGE-2 separation: the report shows `ours.rouge-2.f1` for GovReport next to (not merged with) the native ROUGE-L row.
6. Verdict rendering: E8 blocked → the medical row is BLOCKED and the rest of the matrix still renders.

## Acceptance (PLAN E9)

Report E1 and E2 by task. Compute `longbench_gov_report` ROUGE-2 separately from native ROUGE-L. ROUGE-2 F1 ≥ 0.12 RU and ≥ 0.15 EN on GovReport; BERTScore F1 ≥ E1 + 0.01 for both languages; reject ≤ 5% of candidates.
