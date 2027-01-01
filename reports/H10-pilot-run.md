# H10. Pilot run: A-track pipeline, first pass (operational run)

[Русский](H10-pilot-run_ru.md) · [Execution D5–D6](../specifications/H10-execution.md) · [Pilot manifest](H10-pilot-manifest.md) · [Smoke run](H10-smoke.md) · [Register run](H10-register.md)

**2027-01-01/02, lead machine (autonomous session).** The pilot A-track pipeline ran end-to-end for the first cell: 12 EN `grounded_qa` tasks from the lead-approved MTRAG register (bin 1-512; the four upper bins await Wikipedia/expert tasks — D2 quotas are never padded). All stages completed with `rows_in = rows_ok`; the paid judge spend for the pilot is **4.76 ₽** (plus ≈1.20 ₽ for the smoke: ≈6 ₽ total against the 1 000 ₽ ceiling).

## Stage results

| Stage | Outcome |
|---|---|
| `sources` | 383/383 rows ok (lead-approved register `register-pilot-r1.jsonl`) |
| `split` | 379 groups, all `pilot` (pilot phase keeps everything in `pilot`) |
| tasks | 12 EN `grounded_qa` (bin 1-512 quota of 12; MTRAG references are all short, domains wikipedia 4 / government 4 / cloud 4) |
| `generate --live` | 36/36 pairs: qwen3-8b (cluster 18122), meno-lite (llama 8080), gemma-4 (llama 8081) |
| `review --live` | 36/36 pairs: 216 reviews (108 mistral + 108 glm), all valid JSON verdicts |
| `aggregate` | 36/36 labels ok; quality range 0.00–0.95; judge agreement Pearson 0.949, mean absolute difference 0.089; mistral median 0.8 vs glm 0.6 (model-judge scale offset, expected) |
| `score --live` | 5 616 rows (36 pairs × 156 configs per language, full D5a sweep on the local GPU) |
| `select --pilot` | five-fold simulation complete, no undefined folds (see below) |

## Fold simulation (D6a §Pilot)

Components were assigned to folds by `int(group_id,16) mod 5` and selection was repeated excluding each fold in turn. Winners are unstable across folds (`gte:4:window`, `gte:10:window` ×2, `mnli:13:window`, `bge:24:window`), held-out Pearson 0.73–0.92, four training groups per fold. **This cell is degenerate for selection** (12 groups, one bin, one task type); the D6a rule applies — the pilot must be expanded (Wikipedia/expert tasks, more bins) before selection frequencies and power estimates mean anything. Recorded as a preliminary simulation only; the frozen pilot selection comes from the expanded pilot revision.

## Incidents and fixes (all committed with tests)

- `cascade_vllm` was not in `LOCAL_PROVIDERS` (our cluster wrongly treated as external) — fixed with parametrized tests.
- Per-model `base_url` and `tokenizer_id` manifest fields (one llama-server port per GGUF — llama-server does not validate the `model` field; Z.AI counts with `zai-org/GLM-5.3-Flash`).
- Judge verdict dict from live adapters accepted with the same validation as strings.
- Judge family renamed `glm53` → `glm` (the aggregate panel key); the first review revision was regenerated accordingly.
- `split` before `texts` exists; empty `comparisons.jsonl` and `calibration.json` (no C comparisons and no D6a.3 benchmark yet) unblocked the pipeline.
- Prompts file brought to the stage contract (`review`/`ab`/`c` keyed by language, RU rubrics added); D4b and the milestone-2 contract amended in both languages.

## Pending (unchanged gates)

D4c human ratings and the reviewer assignments, D3a bilingual checks, the B/C registers (Wikimedia RU/EN, Wikidata) and commissioned expert tasks, the upper bins and RU A tasks, the ten-QID translator `trial`, the D6a.3 encoder benchmark (calibration is an empty `{}` until then), and `validate`/`freeze`/`test`/`export`/`verify`, which require the expanded pilot and the human panel.

Status artifacts: `runs/H10/pilot/{sources,split,tasks,texts,pairs,reviews,labels,agreement,events,attempts}.jsonl`, `scores.parquet`, `selection/selection-en-grounded_qa-1-512.json`.
