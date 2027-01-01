# H10. Live smoke run: generators and judges (operational run)

[Русский](H10-smoke_ru.md) · [Execution D5–D6](../specifications/H10-execution.md) · [Live milestone contract](../specifications/H10-d6a-live.md) · [Pilot manifest](H10-pilot-manifest.md) · [Cluster serving](H10-cluster-serve.md)

**2027-01-01, lead machine (autonomous session).** The D6a §Pilot smoke examples ran live through the milestone-4 adapters: one short and one longest feasible A-track example (by evidence volume, from the 12 pilot MTRAG tasks), three generators and two judges. All provider calls succeeded; the paid GLM judge cost ≈ 1.20 ₽. Two model-identity defects were caught and fixed (see Incidents); the smoke run root was reset to a clean revision before the final numbers below.

## Inputs

- Smoke manifest `runs/H10/smoke/manifest.json`: `phase=smoke`, `run_id=smoke`, the eight pinned models, budget ceiling 1 000 ₽, concurrency 1. `check` passes (`check.json`).
- Two tasks from the pilot A set (`runs/H10/pilot/tasks.jsonl`): the shortest and the longest by total evidence volume (1 647 and 8 014 chars), 8 texts (6 evidence + 2 references).
- Live services: cascade vLLM `qwen3-8b` (127.0.0.1:18122), `mistral-small-4` (18212) — both up in holder 140648; local llama-server `meno-lite` on 8080 (`/usr/local/bin` build, qwen2 architecture) and `gemma-4` on 8081 (the H9 llama.cpp b13880 build, `/tmp/opencode/h9-llama/llama-b13880/` — the 2025 system binary does not support the `gemma4` architecture). Endpoints are pinned per model via the new `base_url` manifest field, so no environment variables were needed.

## Results

| Stage | Outcome |
|---|---|
| `generate --live` | 2 tasks × 3 generators = 6 pairs, all `ok`, three distinct answers per task (qwen3-8b via the cluster, meno-lite and gemma-4 via llama-server) |
| `review --live` | 6 pairs × 3 views × 2 judges = 36 reviews, all valid: 18 mistral + 18 glm (family `glm53` in the first smoke revision, renamed to `glm` — the aggregate panel key), scores spread over 0–10, `rows_in=6, rows_ok=6` |
| I1 rendering | GLM: the counter's `count_chat` equals the server-reported prompt tokens exactly (569 = 569 on the sampled call); vLLM and llama-server returned usage as well |
| Cost | Paid calls (glm-5.3-flash) recorded ≈ **1.20 ₽** total from server usage; cluster and GGUF calls are free. Well inside the 1 000 ₽ ceiling |

## Incidents caught by the smoke

1. **Model identity swap (llama-server alias leniency).** The first smoke revision routed `gemma-4` to the `meno-lite` server: llama-server accepts any `model` field, and with the same seed two families produced byte-identical answers for one task. Detected by comparing candidate hashes, fixed by pinning per-model `base_url` (a new `models[]` field, tested) and serving each GGUF on its own port. The contaminated gemma4 rows were removed and regenerated; `attempts.jsonl` retains the incident record.
2. **Judge verdict as dict.** The milestone-4 live adapters parse judge output into a dict, but `_judge_call` expected a raw string — all first-run reviews were rejected. Fixed with shared verdict validation for both string and dict outputs (`_judge_verdict_values`, TDD: `test_dict_judge_output_accepted`, `test_dict_judge_output_validated`).
3. **Tokenizer repositories.** GGUF entries count with the unquantized base tokenizers (`bond005/meno-lite-0.1`, `google/gemma-4-E4B-it`), and Z.AI's `glm-5.3-flash` counts with `zai-org/GLM-5.3-Flash` — fixed with the `tokenizer_id` field (tested); the cluster tokenizers are now in the local offline HF cache.

## Notes and next steps

- The smoke covers generators and judges; the translator smoke is part of the ten-QID `trial` once the B-track register (Wikimedia RU/EN, Wikidata) is curated, which remains human work.
- The older system `llama-server` binary (June 2025) lacks the `gemma4` architecture; the H9 b13880 build is used for gemma-4. Record both in `hardware.software` for the pilot run.
- The pilot A-track generation (12 EN MTRAG tasks, bin 1-512) can start from the same pinned endpoints; the four upper bins wait for Wikipedia/expert tasks (D2: quotas are never padded).
- Pilot gates that need humans (D4c ratings, D3a bilingual checks, reviewer assignments) stay open until the lead and students staff them.

Status artifacts: `runs/H10/smoke/{events,attempts,pairs,texts,reviews}.jsonl`, `runs/H10/smoke/logs/llama-*.log`. The pilot manifest and this smoke manifest share the same model pins (`tokenizer_id`, `base_url`, revisions and template hashes).
