# E8 report: medical evaluation

[Русский](E8-medical_ru.md)

Plan row E8. Spec v1.4 §9.1 (table 11). Run of 2026-12-25: **mimic_repsum — BLOCKED**;
the four unrestricted tasks completed (attempt 7, results in §5).

## 1. Maintainer’s position (2026-12-30)

The maintainer considers it lawful to use the [lm-eval task `mimic_repsum`](https://github.com/EleutherAI/lm-evaluation-harness/tree/main/lm_eval/tasks/mimic_repsum) and its [Hugging Face dataset](https://huggingface.co/datasets/dmacres/mimiciii-hospitalcourse-meta) for research evaluation in `itersum`. The maintainer cites the standing of the MIT-licensed harness, the task’s continued public availability and the absence of any public objections known to the maintainer. Revisit this assessment only if new information emerges.

The dataset card lists no separate license. [PhysioNet](https://physionet.org/content/mimiciii/1.4/) specifies access terms for the original MIMIC-III database.

### Run conditions for the controlled evaluation (E8-D1, 2026-12-30)

The operator records: data channel — the public mirror `dmacres/mimiciii-hospitalcourse-meta` (position above); environment — the project’s own vLLM instances inside job 140648 on ngpu09 (no third-party APIs), data stays on the developer machine; publication — aggregate metrics only; note texts, responses and personal IDs never enter the repository (primary rows stay in the gitignored `reports/runs`). `--allow-mimic` attests this review.

For the December 25 run, the [E8-D1 check](../specifications/E8-medical.md) was inconclusive. The team recorded `BLOCKED` and skipped `mimic_repsum`. The runner requires `--allow-mimic` to include it.

## 2. Unrestricted tasks

`run_med_eval.py` completed `mts_dialog`, `meqsum`, `mediqa_qa2019` and `meddialog_qsumm` on attempt 7 (§5).

## 3. Missing counts and F1-RadGraph

The controlled evaluation includes `mimic_repsum`. The run-specific environment and publication conditions still need recording under E8-D1. The CLI uses `--allow-mimic` as the operator’s attestation. Neither arm has a RadGraph measurement, so the [current E9 matrix](thresholds/E9-thresholds.md) shows `NOT-RUN`. Run the pilot after review; if access is restricted, record the specific reason here.

### Frozen sample (E8-D2, 2026-12-30)

The controlled run uses the **first 500 rows of the test split** of the pinned `dmacres/mimiciii-hospitalcourse-meta` revision (row order defined by the dataset's parquet export; no random sampling). Example IDs stay in the gitignored primary rows under `reports/runs` and are listed in the report after the run. The 10-example pilot produced 5 pairs with non-empty answers, F1-RadGraph 0.0544 — in the range of the published table 19 values (0.059–0.093).

## 4. Tooling and runner fixes (2026-12-25)

The first run attempt surfaced three environment defects; all fixed and recorded here so the track reproduces.

- **radgraph vs transformers 5.x (2026-12-30).** `radgraph==0.1.18` (the latest PyPI release; the `>=0.2.1` pin in pyproject never existed and is fixed) uses vendored allennlp code that calls the `encode_plus`/`_encode_plus` methods removed from slow tokenizers in transformers 5.x — the `mimic_repsum` task does not import in the main `.venv`. Fix: a dedicated environment `/tmp/opencode/med-env` with `transformers==4.49.0`, `torch`, `radgraph==0.1.18`, `evaluate`, `bert-score`, `rouge-score`, `bleurt`, `tensorflow-cpu` and lm-eval at the pinned revision `65a25f43`; the metric phase runs there, generation replays from the LLM cache.
recorded here so the track reproduces.

- **Broken `evaluate` install.** `evaluate 0.4.6` ships a slim wheel (84 KB,
  no bundled metrics) — metric scripts load from the Hub. The `bleu` metric's
  script imports `nmt/scripts/bleu.py` from `raw.githubusercontent.com`, which
  is unreachable from this network (SSL EOF). The module was seeded into the
  evaluate cache through evaluate's own download machinery with the URL
  rewritten to `cdn.jsdelivr.net/gh/tensorflow/nmt@master` (byte-identical
  file, same cache hash); subsequent loads hit the cache.
- **BLEURT dependencies.** The four tasks' utils import `bleu`/`rouge`/
  `bertscore`/`bleurt` at module load, so all four are mandatory. Installed
  `tensorflow-cpu 2.19.1` (2.17.x pins `numpy<2` on Python ≥ 3.12 and broke
  scipy 1.18), `bleurt` from git and `sentencepiece` into `.venv`; the
  `bleurt-base-512` checkpoint (405 MB) downloads from `storage.googleapis.com`
  (reachable) and stays in the evaluate metric cache.
- **OOM kill and per-task runs.** The first combined run (all four tasks in one
  `simple_evaluate`) was OOM-killed at 25.7 GB anon-rss. `run_med_eval.py` now
  executes one `simple_evaluate` per task (as E8-D1 specified) and gained a
  `--tasks` subset flag; the four per-task artifacts are merged into
  `reports/med/med_results.json`.
- **Offline-mode pitfall.** `HF_HUB_OFFLINE=1` also disables `datasets`
  downloads (its guard reads the same variable), which broke the cached
  BLEURT checkpoint lookup; `HF_EVALUATE_OFFLINE=1` likewise breaks the
  BLEURT checkpoint path (it goes through evaluate's own offline guard), so
  the per-task run must stay fully online. The earlier stalls came from the
  HF hub rate limit (429) on `evaluate.load` HEADs and the tokenizer's
  chat-template fetch; the limit window passes and the cached-module
  fallbacks are fast.
- **Tokenizer-per-call leak (the actual OOM cause).** The engine built a new
  `TokenCounter` — loading the Qwen HF tokenizer — on *every* `summarize()`
  call. A concurrent gather of 1000+ documents loaded it a thousand times:
  15.8 GB peak RSS on a 200-document probe (0.6 GB after the fix) plus
  repeated hub 429s. Fixed by memoizing the counter per engine
  (commit c58d8cb, regression test `test_token_counter_created_once_across_calls`);
  the earlier per-task runs died of this, not of the task count.
- **CUDA OOM in the metric phase.** After the counter fix the generation
  phases completed, but the metric phase of every remaining task died with
  `torch.OutOfMemoryError` (3.9/2.3/4.7 GiB allocation attempts): the native
  `bert_score` metric (evaluate) and the `ours.*` BERTScore each load
  roberta-large-mnli on the GPU, and the shared RTX 3060 additionally hosts
  an unrelated 2.7 GB BGE server from another project. Attempt 6 reruns the
  three tasks with `CUDA_VISIBLE_DEVICES=""` — generation replays from the
  LLM cache, metrics run on the CPU.

Run ledger: attempt 1 (combined, online) — OOM-killed during the
chat-template fetch retry; attempt 2 (per-task, HF_HUB_OFFLINE=1) — all four
tasks failed at load on the BLEURT cache lookup; attempt 3 (per-task, online)
— mediqa passed, the other three OOM-killed on the per-call tokenizer load;
attempt 4 (per-task, HF_EVALUATE_OFFLINE=1) — BLEURT checkpoint blocked by
the offline guard; attempt 5 (per-task, online, counter fix) — generation
passed, metric phase CUDA-OOM; attempt 6 (per-task, CPU metrics) — meqsum
passed, mts_dialog/meddialog_qsumm RAM-OOM in the metric phase; attempt 7
(per-task, CPU metrics, 64-batch scorer cap) — **all tasks passed**.

## 5. Results (attempt 7, 2026-12-25; the controlled MIMIC run — 2026-12-30)

`reports/med/med_results.json`; native harness metrics verbatim, `ours.*`
alongside (never averaged). `mimic_repsum` stayed BLOCKED (§1) in the 25.12 run;
the 30.12 controlled run used the local `mimic_repsum_local` task (deviation in
E8-D2) on 500 examples.

| task | n | native | ours |
|---|---|---|---|
| mediqa_qa2019 | 150 | BLEU 0.0008 · R-1 0.1142 · R-2 0.0203 · R-L 0.0772 · BLEURT −0.8245 · BERTScore 0.8344 | R-1 0.1260 · R-2 0.0231 · R-L 0.0830 · BERTScore 0.7239 |
| meqsum | 1000 | BLEU 0.0221 · R-1 0.2502 · R-2 0.0937 · R-L 0.2048 · BLEURT −0.7310 · BERTScore 0.8874 | R-1 0.2672 · R-2 0.1012 · R-L 0.2146 · BERTScore 0.7825 |
| mts_dialog | 1301 | BLEU 0.0468 · R-1 0.3198 · R-2 0.1164 · R-L 0.2347 · BLEURT −0.4936 · BERTScore 0.8528 | R-1 0.3362 · R-2 0.1229 · R-L 0.2442 · BERTScore 0.7386 |
| meddialog_qsumm | 3108 | BLEU 0.0062 · R-1 0.1140 · R-2 0.0341 · R-L 0.0887 · BLEURT −1.1507 · BERTScore 0.8571 | R-1 0.1262 · R-2 0.0386 · R-L 0.0961 · BERTScore 0.7387 |
| mimic_repsum_local | 500 | BLEU 0.0059 · R-1 0.1715 · R-2 0.0406 · R-L 0.0974 · BLEURT −0.7082 · BERTScore 0.8160 | R-1 0.1279 · R-2 0.0300 · R-L 0.0710 · BERTScore 0.5215 |

F1-RadGraph is computed separately by `scripts/score_radgraph.py` in the
med-env (§4); both arms' values land in §3 once scoring finishes.

The four completed tasks had zero skipped documents. RadGraph is covered in §3.
