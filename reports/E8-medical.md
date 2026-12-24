# E8 report: medical track — permissions gate (2026-12-24)

Plan row E8. Spec v1.4 §9.1 (table 11). Status: **mimic_repsum — BLOCKED**; the
four unrestricted tasks are scheduled after the EN ladder releases the LLM endpoint.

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
