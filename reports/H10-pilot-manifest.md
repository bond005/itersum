# H10. Pilot manifest: assembly (operational run)

[Русский](H10-pilot-manifest_ru.md) · [Execution D5–D6](../specifications/H10-execution.md) · [Live milestone contract](../specifications/H10-d6a-live.md) · [Register run](H10-register.md) · [Cluster serving](H10-cluster-serve.md)

**2027-01-01, lead machine.** The pilot manifest `runs/H10/pilot/manifest.json` (schema H10.1, `run_id=pilot`, `phase=pilot`) is assembled and passes `check` with zero errors (`check.json`, manifest SHA-256 `51462535f5c53248c77fe91d50950ae60db4a389f74631902903aec5bf4e2a80`). The run root is outside version control. All model pins, price cards and hashes below were verified today against live sources; nothing in the file is a placeholder.

## Models

| Role | Family | Model | Provider / served id | Context / output cap | Pins |
|---|---|---|---|---|---|
| judge | mistral | `mistralai/Mistral-Small-4-119B-2603` | cascade vLLM, `mistral-small-4` (18212) | 32 768 / 4 096 | revision `7ecb947b…`, template `e1ac482f…`, bf16, `reasoning_effort=none`, seed |
| judge | glm53 | `glm-5.3-flash` | Z.AI | 1 048 576 / 4 096 | tokenizer `46a050be…`, template `2614a3c8…`, thinking enabled + `reasoning_effort=low`, 41.50 ₽/1M |
| generator | qwen38 | `Qwen/Qwen3-8B` | cascade vLLM, `qwen3-8b` (18122) | 32 768 / 12 288 | revision `b968826d…`, template `a55ee1b1…`, bfloat16, `chat_template_kwargs={"enable_thinking": false}`, seed |
| generator | meno | `bond005/meno-lite-0.1-gguf` | llama-server, `meno-lite` | 16 384 / 12 288 | gguf `c3fa942e…` (`271223b4…`), tokenizer `a1c712fb…`, template `c65f64c2…`, IQ3_M, seed |
| generator | gemma4 | `unsloth/gemma-4-E4B-it-GGUF` | llama-server, `gemma-4` | 16 384 / 12 288 | gguf `bfc15c38…` (`0980898d…`), tokenizer `4ecc2ba6…`, template `0a2c8073…`, Q3_K_M, seed |
| reserved generator | gigachat4 | `sber/gigachat-4` | RouterAI, provider `cloud-ru` only | 1 000 000 / 12 288 | 9.10 ₽/1M, seed, reasoning intent `low` |
| translator | inkling2 | `thinkingmachines/inkling-2-mini` | RouterAI, provider `deepinfra` only | 1 048 576 / 8 192 | fp4, 32.37 ₽/1M, seed, reasoning intent `low` |
| translator | qwen3827 | `Qwen/Qwen3.8-27B` | cascade vLLM, `qwen3.8-27b` (18123) | 16 384 / 8 192 | revision `37561816…`, template artifact `qwen38_nothink.jinja` `ed5225ad…`, bfloat16, seed |

Role notes: `gigachat4` carries role `reserved_generator`, so the pilot `generate` stage uses only the three core families (D6a: the fourth generator does the access-and-cost trial in the pilot and enters the main run on test after freeze). Cluster revisions were verified by comparing `config.json` SHA-256 on `/storage2/bi/models/` with HF `main` (all three match); tokenizer files for all eight models are now in the local offline HF cache. `api_version_id` holds the served model names (`qwen3-8b`, `qwen3.8-27b`, `mistral-small-4`), not the HF ids (vLLM 404s on the HF id, per the [serving report](H10-cluster-serve.md)). Each model pins its own endpoint via `base_url` (three cluster ports 18212/18122/18123 and two llama-server ports 8080/8081 — one port per served GGUF; llama-server does not validate the `model` field, see the [smoke report](H10-smoke.md)), and `tokenizer_id` separates the counting tokenizer from the weights for the GGUF entries (`bond005/meno-lite-0.1`, `google/gemma-4-E4B-it`) and for Z.AI (`zai-org/GLM-5.3-Flash`).

## Prices

One `price` per model = output price in RUB per 1M tokens (the dominant cost for generation). Full rate cards:

| Model | Input | Output | Cached input | Source |
|---|---|---|---|---|
| `glm-5.3-flash` | 12.45 ₽ | 41.50 ₽ | 2.49 ₽ | [Z.AI pricing](https://docs.z.ai/guides/overview/pricing), $0.15/$0.50/$0.03 × CBR USD 83.0028 (2026-12-31), retrieved 2027-01-01 |
| `inkling-2-mini` @ deepinfra (fp4, priority) | 8.09 ₽ | 32.37 ₽ | 1.62 ₽ | [RouterAI endpoints API](https://routerai.ru/api/v1/models/thinkingmachines/inkling-2-mini/endpoints) |
| `gigachat-4` @ cloud-ru | 9.10 ₽ | 9.10 ₽ | — | [RouterAI endpoints API](https://routerai.ru/api/v1/models/sber/gigachat-4/endpoints) |

Provider pins are hard: `decoding.provider = {"only": ["deepinfra"]}` / `{"only": ["cloud-ru"]}`; quantization recorded in `precision` (fp4 / unknown). The RouterAI `reasoning` knob is not in the adapter whitelist (`reasoning_effort`/`thinking` only), so reasoning stays at the provider default until the smoke probe; the D6a incident note (reasoning consuming the reserve) applies — reserves already include reasoning.

## Integrity hashes

| Field | Value | Meaning |
|---|---|---|
| `git_commit` | `d2a3c86d…` | repository HEAD at assembly |
| `patch_sha256` | `e3b0c442…` | `git diff --binary HEAD` (empty: tree clean) |
| `lock_sha256` | `36eda329…` | `.venv/bin/pip freeze` (Python 3.12.7) |
| `protocol_sha256` | `9952bfd1…` | `specifications/H10-execution.md` |
| `prompts_sha256` | `f892a989…` | `specifications/H10-prompts.json` (review/ab/c keyed by language, RU rubrics added), copied to the run root as `prompts.json` |
| `source_registry_sha256` | `2897b035…` | `runs/H10/data/register-pilot-r1.jsonl` (383 rows, all three permissions approved by the lead, 2027-01-01) |
| `split_sha256` | `null` | no split map yet (pinned in the next immutable revision) |

## Budget, approval, analysis

- Budget: RUB, ceiling **1 000 ₽**, input cap 50M, output cap 10M tokens, 24 GPU-hours, 80 reader-hours, concurrency 1 (D6a start), memory/latency caps unset.
- Approval: owners `[lead]`, 2027-01-01, all 16 stages permitted, protocol digest = `protocol_sha256`, authorization references the approved δ=0.02/ε=0.02 and the ceiling.
- Analysis: EN/RU; tasks `grounded_qa`, `explanation`, `single_summary`, `multi_summary` (A), `editions` (B), `relatedness` (C); boundaries 512–8192 (five bins, D2 quotas); the full D5a sweep of **180 scoring configs** (gte 1–12, bge 1–24 × full/window/prefix; mbert/xlmr 1–12, mnli/rosberta 1–24 × window); δ=ε=0.02; 10 000 resamples; reserved family `gigachat4`; planned groups 100 A / 100 B / 50 C per language.

## Artifacts

69 entries: inputs `register` (`../data/register-pilot-r1.jsonl`, the lead-approved revision), `prompts`, `chat_template_qwen3827`; planned tables `sources`, `texts`, `tasks`, `split`, `links`, `lineage`, `pairs`, `comparisons`, `reviews`, `labels`, `facts`, `agreement`, `scores.parquet`, `calibration`, `trial`, `results`; and **50 selection cells** (`selection:<lang>:<task>:<bin>` for four A tasks and one B task × five bins × two languages). Nothing in the list duplicates an artifact type. Realized so far: `sources` 383/383 rows ok, `split` 379 groups (all `pilot`), `tasks` 12 EN grounded_qa (bin 1-512 quota; MTRAG references are all short — upper bins wait for Wikipedia/expert tasks, D2 quotas are never padded), `texts` 48.

## Pending before live calls

1. D4a register rights: **done** — lead decision 2027-01-01, all 383 MTRAG rows `use/send/redistribute=true` (`register-pilot-r1.jsonl`). The B/C registers (Wikimedia RU/EN, Wikidata, commissioned expert tasks) are not yet curated.
2. Smoke manifest and probes: one short and the longest feasible example per role through `run --stage … --live`, the client-render vs server-echo check, and pinning the actual RouterAI reasoning behavior; the fourth-generator access-and-cost trial uses the pinned gigachat4 record.
3. The ten-QID translator `trial` (needs both live translators and a Cascade allocation; holder 140648 lives ~1.5 days — relaunch via `scripts/h10_cluster_serve.sh` and re-check the tunnels).
4. Local GGUF serving: start llama-server with aliases `meno-lite`/`gemma-4`, context ≥ 16 384, and set `H10_LLAMA_BASE_URL`; `H10_VLLM_BASE_URL` must point at the SSH-tunneled cluster endpoints.
5. Tokenizers: `inkling-2-mini` and `gigachat-4` have no public HF tokenizer (counting tokenizer for RouterAI models is `null` in this revision; pinned if HF repos appear or the lead supplies one).

After each pilot step the paired run reports `reports/H10-<run>.md` and `_ru.md` record the operational outcome; the manifest itself is immutable per stage (`state.json`), and any change requires a new revision.
