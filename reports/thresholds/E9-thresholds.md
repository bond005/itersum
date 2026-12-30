# E9. Controlled evaluation: pending

[Русский](E9-thresholds_ru.md)

[Current inputs](thresholds.json) · [Protocol](../../specifications/E9-thresholds.md) · [Readiness](../E-stage.md)

`NOT-RUN` means no usable measurement under this protocol. No controlled manifests have been accepted. Required checks remain open.

| Check | Status | Reason / target |
|---|---|---|
| ru.rouge-2 | NOT-RUN | Full RU comparison pending; informational 0.12 |
| en.rouge-2 | NOT-RUN | Controlled GovReport pending; informational 0.15 |
| ru.bertscore-delta | NOT-RUN | E7: 80/100 IDs sampled; require ≥ +0.01 on R > 1 |
| en.bertscore-delta | NOT-RUN | E6: 150/203 IDs sampled, QMSum pending; require ≥ +0.01 on R > 1 |
| rejection | NOT-RUN | Missing generation counters; maximum 5% |
| radgraph | NOT-RUN | [E8](../E8-medical.md) review and both arms pending; require ≥ baseline |

## Archived inputs, excluded from acceptance

- [December 25](archive/2026-12-25.json): EN +0.0112 on 59 pairs from `paired-en`, RU +0.0027 on 20 legal texts. The snapshot used selected subsets. The medical task was skipped (`BLOCKED`).
- [December 29](archive/2026-12-29.json): EN +0.0035 across all 150 `paired` IDs; only the 50 books average +0.0112. RU omitted. The 150 accepted and zero rejected counts are unverified; discard the rejection verdict. `medical_blocked=false` does not establish access or an observed score.

The runs differ in population and configuration. Neither supplies the pre-generation lengths and complete counters required by E9-D3/D4. Never infer membership from unequal summaries.
