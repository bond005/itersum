# H10. Calibration panel: first human ratings and judge calibration (operational run)

[Русский](H10-pilot-calibration_ru.md) · [Execution D5–D6](../specifications/H10-execution.md) · [Assessor instructions](../specifications/H10-d4c-assessor.md) · [Pilot run](H10-pilot-run.md)

**2027-01-02.** The first calibration panel was rated and ingested into the pilot pipeline: 36 A/EN items (all 12 pilot groups × 3 candidates; D4c takes all groups when fewer than 20), two readers, plus the repeated tenth with fresh IDs. Panel tooling: `scripts/h10_panel.py build/ingest` (forms `runs/H10/pilot/panel/forms/h1.csv`, `h2.csv`; neutral `form_id`s, private `panel/mapping.json`; no model identifiers reach the readers — 0 masked).

## Results

| Measure | Value |
|---|---|
| Items rated | 36 (12 tasks × 3 candidates), `labels.human` 36/36 |
| Reader agreement (QWK, h1 vs h2) | **0.949** (gate ≥ 0.60 ✓) |
| Reader Spearman / MAE / exact | 0.929 / 0.056 / 0.556 |
| Judge calibration: Spearman `quality` ↔ `human` | **0.937** (bootstrap 95% CI 0.839–0.977; gate ≥ 0.70 ✓) |
| Spearman mistral ↔ human / glm ↔ human | 0.940 / 0.928 |
| `quality` ↔ `human` MAE / exact | 0.053 / 0.361 |
| Stability repeats (4 items × 2 readers) | 8/8 exact matches with the first rating |

The D6a.4 gates for A/B on this cell pass: reader kappa ≥ 0.60 and Spearman `quality` vs `human` ≥ 0.70. The pinned judges (Mistral-Small-4 and GLM-5.3-Flash) reproduce human expert ordering well on this cell; the measured calibration (Spearman 0.937) is the number future claims about human agreement will carry.

## Caveats (recorded, not hidden)

- One cell only: A/EN, `grounded_qa`, bin 1-512, 12 groups. The panel must be extended with the upper bins, RU and the B/C tracks as their data arrives (D6a: expand the pilot before selection conclusions).
- The ten largest judge-disagreement pairs are rated but flagged in the mapping; they are excluded from agreement estimates per D4c.
- C gates (≥70% decisive agreement, ≥50% decisive comparisons) and B coverage/support calibration have no data yet.

Status artifacts: `runs/H10/pilot/reviews.jsonl` (80 `kind="human"` rows: 72 primary + 8 repeats), `labels.jsonl` (`human` per item), `panel/mapping.json`.
