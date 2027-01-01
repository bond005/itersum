# H10. Cluster serving on ngpu09 (operational run)

[Русский](H10-cluster-serve_ru.md) · [Execution D5–D6](../specifications/H10-execution.md) · [Live milestone contract](../specifications/H10-d6a-live.md)

**2027-01-01.** The H10 vLLM services were placed on the free GPUs of node `ngpu09` (Cascade, partition `a800`) inside the neighbour project's holder job 140648 (`meno9981-f3`, same `bi` account). The holder is explicitly designed for sharing: its header says everything on the node runs via `srun --jobid=<this job> --overlap`; the placement follows the existing H9 precedent (`scripts/h9_mistral_serve_140648.sh`) and was done without touching the neighbour's processes.

## GPU state before placement

`nvidia-smi` on ngpu09: GPUs 0,1,2,3,5,8 occupied by the neighbour (~66–75 GB each); **GPUs 4, 6, 7, 9 free** (4 MB each). We took GPUs **7 and 9** and left 4 and 6 free for the neighbour's waves.

## Services (run as steps of job 140648)

| Role | Model | GPU | Port | Context | Script | Status |
|---|---|---|---|---|---|---|
| Judge | `Mistral-Small-4-119B-2603` | 1,3 (TP=2) | 18212 | 32,768 | existing H9 service (reused) | up |
| A generator | `Qwen3-8B` | 9 | 18122 | 32,768 | `scripts/h10_serve_qwen3_8b.sh` | up, probed |
| B translator | `Qwen3.8-27B` | 7 | 18123 | 16,384 | `scripts/h10_serve_qwen38.sh` | up, probed |

Notes: the H9 Qwen3-8B service on 18213 has `max-model-len 8192` — too small for the H10 output budgets (up to 12,288), hence a dedicated serve. The translator uses the cluster's `qwen38_nothink.jinja` template; the generator gets `chat_template_kwargs={"enable_thinking": false}` per call from the manifest `decoding`. Environment: `actual_env` (vLLM with CUDA 12.6), caches under `/storage2/bi` per the cluster conventions.

## Probes through the live adapters

Both endpoints answer through `scripts/h10_probe.py`-style calls via the milestone-4 `LiveProvider`:

- `qwen3-8b`: one-word answer "Paris", `stop`, usage 24/2, no thinking content with the template kwargs.
- `qwen3.8-27b`: "Hello, world.", `stop`, usage 27/5, no thinking via the pinned template.

Found and pinned: the manifest `models[].api_version_id` must hold the **served model name** (`qwen3-8b`, `qwen3.8-27b`, `mistral-small-4`), not the HF id — vLLM returns 404 for the HF id. The probe confirmed this is required for the pilot manifest.

## Tunnels to the workstation

- Existing H9 tunnels reused: `127.0.0.1:18212 → ngpu09:18212` (judge), `18213` (H9 Qwen3-8B, not used by H10).
- New tunnel (pid 2913249): `127.0.0.1:18122 → ngpu09:18122`, `127.0.0.1:18123 → ngpu09:18123`.

## Lifetime and risks

The services are steps of the holder job and die with it: job 140648 has ~1.5 days left; the dependent continuation 140807 will take over the node. On holder restart the serves must be relaunched (`scripts/h10_cluster_serve.sh`), and the tunnel re-checked. GPU sharing is by convention on this cluster (SLURM GRES is unavailable) — the placement was coordinated with the operator per the cluster rules. Standalone sbatch variants for the new serves are the next step if a separate allocation becomes available.
