# H10. Provider access-and-cost probe (operational run)

[Русский](H10-probe_ru.md) · [Execution D5–D6](../specifications/H10-execution.md) · [Live milestone contract](../specifications/H10-d6a-live.md) · [Live report](H10-d6a-live.md)

**2027-01-01, lead machine.** One short call per cloud provider through the live adapters (`scripts/h10_probe.py`, a single-word prompt, temperature 0); the Cluster (Cascade) check was read-only. This is the D6a §Pilot.1 access-and-cost trial, not a research run. Approximate cost of the whole probe: well under 1 RUB.

## Cloud endpoints

| Provider | Model | Result | Usage (in/out) | Latency | Note |
|---|---|---|---|---|---|
| Z.AI | `glm-5.3-flash` | stop, ok | 20 / 3 | ~1.4–1.8 s | thinking `enabled`, `reasoning_effort=low` accepted |
| RouterAI | `thinkingmachines/inkling-2-mini` | stop, ok | 23 / 66 | ~1.0–1.2 s | with `max_tokens=64` the response was empty (reasoning consumed the budget) — reserve must cover reasoning, as in the Z.AI incident note |
| RouterAI | `sber/gigachat-4` | stop, ok | 16 / 47 | ~1.7 s | Cloud.ru provider reachable via RouterAI |

Both API keys were already present in the environment; no credentials were logged or stored. The judge adapter's JSON-only parse correctly rejected the probe's plain-text reply on the first attempt (role mismatch in the probe script, fixed; not a provider issue).

## Cascade cluster (read-only check)

- SSH to the head node works (operator's key, batch mode). Current state: `a100` fully allocated (ngpu02–08) with ngpu01 drained; `a800` ngpu09 allocated; two long jobs of other `bi` projects are running with pending dependents (140741 on ngpu07, 140648 on ngpu09).
- The H10 models are present on `/storage2/bi/models/`: `Mistral-Small-4-119B-2603` (judge), `Qwen3-8B` (A generator), `Qwen3.8-27B` (B translator). `/storage2/bi` has 1.5 T free of 9.2 T.
- Serving vLLM for the pilot requires a queued SLURM allocation and coordination with the operator (shared `bi` account, other projects active). No job was submitted in this probe.

## Next

Pin in the pilot manifest: RouterAI prices and the provider-pinning fields, `chat_template_sha256` for the cluster models, and the GLM/Qwen tokenizer revisions; then run the smoke examples through `run --stage … --live` with the approved manifest and the ten-QID translator `trial` when a Cascade allocation is available.
