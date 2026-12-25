# E8 report: medical track — permissions gate (2026-12-24, updated 2026-12-25)

Plan row E8. Spec v1.4 §9.1 (table 11). Status: **mimic_repsum — BLOCKED**;
the four unrestricted tasks completed (attempt 7, results in §5).

## 1. Permission statement (the gate outcome)

**BLOCKED.** The check failed on both prongs of E8-D1:

- **No local evidence of PhysioNet credentialed access.** No PhysioNet account
  configuration (`~/.netrc`), no signed MIMIC DUA, no CITI-training records and
  no MIMIC-derived data in the local caches or on `/storage2` were found on the
  developer machine (checked 2026-12-24).
- **The mirror is an unauthorized redistribution.** `dmacres/mimiciii-hospitalcourse-meta`
  (the dataset `mimic_repsum` loads) is public on the Hub (`gated: false`) but
  declares **no license** and carries no dataset card. Its content — discharge
  summaries and clinical notes (`target_text`, `notes`) with shifted dates — is
  derived from MIMIC-III `NOTEEVENTS`, which is distributed under the PhysioNet
  DUA. The DUA prohibits redistribution; the mirror therefore does not
  constitute a lawful access path even for DUA signatories.

Per E8-D1, the whole MIMIC track is marked blocked: no download, no run, no
publication of MIMIC-derived results. `scripts/run_med_eval.py` refuses to
touch `mimic_repsum` without both a verified permission and `--allow-mimic`.

### Unblocking checklist

1. Credentialed PhysioNet account (developer's own registration).
2. Signed MIMIC-III (v1.4) DUA and completed CITI "Data or Specimens Only
   Research" course; both verifiable on the PhysioNet profile page.
3. Access the data through the **official PhysioNet distribution**
   (`physionet.org/content/mimiciii`), not the Hub mirror, and record the
   version used. The mirror stays out of the pipeline regardless.
4. Publication check: per the DUA, published results must not contain
   identifying data; this is satisfied by reporting metrics only (the runner
   already reports aggregates, not notes).

## 2. Unrestricted tasks

`mts_dialog`, `meqsum`, `mediqa_qa2019`, `meddialog_qsumm` use openly licensed
data and are not affected by the gate. They are not yet run: the shared EN LLM
endpoint (qwen, ngpu09:18118) is occupied by the E6 ladder. They run after the
ladder with the same `run_med_eval.py` flow, `mimic_repsum` excluded.

## 3. Missing counts and F1-RadGraph

Not applicable while the track is blocked: `mimic_repsum` did not run, so there
is no F1-RadGraph number and no E1 baseline comparison (recorded as NOT-RUN in
the E9 report).

## 4. Tooling and runner fixes (2026-12-25)

The first run attempt surfaced three environment defects; all fixed and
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

## 5. Results (attempt 7, 2026-12-25)

`reports/med/med_results.json`; native harness metrics verbatim, `ours.*`
alongside (never averaged). `mimic_repsum` BLOCKED (§1).

| task | n | native | ours |
|---|---|---|---|
| mediqa_qa2019 | 150 | BLEU 0.0008 · R-1 0.1142 · R-2 0.0203 · R-L 0.0772 · BLEURT −0.8245 · BERTScore 0.8344 | R-1 0.1260 · R-2 0.0231 · R-L 0.0830 · BERTScore 0.7239 |
| meqsum | 1000 | BLEU 0.0221 · R-1 0.2502 · R-2 0.0937 · R-L 0.2048 · BLEURT −0.7310 · BERTScore 0.8874 | R-1 0.2672 · R-2 0.1012 · R-L 0.2146 · BERTScore 0.7825 |
| mts_dialog | 1301 | BLEU 0.0468 · R-1 0.3198 · R-2 0.1164 · R-L 0.2347 · BLEURT −0.4936 · BERTScore 0.8528 | R-1 0.3362 · R-2 0.1229 · R-L 0.2442 · BERTScore 0.7386 |
| meddialog_qsumm | 3108 | BLEU 0.0062 · R-1 0.1140 · R-2 0.0341 · R-L 0.0887 · BLEURT −1.1507 · BERTScore 0.8571 | R-1 0.1262 · R-2 0.0386 · R-L 0.0961 · BERTScore 0.7387 |

No skipped documents (missing counts: 0). F1-RadGraph stays NOT-RUN with the
blocked MIMIC track.
