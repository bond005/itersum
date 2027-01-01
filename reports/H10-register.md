# H10. D4a register: MTRAG candidates (operational run)

[Русский](H10-register_ru.md) · [Data D2–D4](../specifications/H10-corpus.md) · [Live milestone contract](../specifications/H10-d6a-live.md) · [Live report](H10-d6a-live.md)

**2027-01-01, lead machine.** Candidate rows for the A track were built from IBM MTRAG at the pinned revision `e0970de1b1207c2a9506adf238e6e1a22037e38a` with `scripts/h10_register.py mtrag`.

## Inputs and provenance

- Source: `mtrag-human/generation_tasks/reference.jsonl` at the pinned revision, 842 rows (709 `ANSWERABLE`, 68 `PARTIAL`, 55 `UNANSWERABLE`, 10 `CONVERSATIONAL`), SHA-256 `b3dde407…` (kept as `runs/H10/data/mtrag-reference.jsonl`, outside version control).
- H9 exclusion: whole conversations from `data/h9-dataset/bertscore-text-pairs/mtrag_tasks.csv` (141 turns) — 358 MTRAG rows removed (H10-corpus D4a).
- Eligibility: `ANSWERABLE`, exactly one target, nonempty evidence, instruction from the last dialogue turn; 101 rows failed these filters.

## Output

- `runs/H10/data/register.jsonl`: **383 candidate rows**, one extraction file each under `runs/H10/data/mtrag-extracted/`.
- All permissions `use_ok=false`, `send_ok=false`, `redistribute_ok=false` (deny by default; the lead approves permissions after rights review per passage).
- Validation: the real `sources` stage reads all 383 rows — `rows_in=383, rows_ok=0, rows_excluded=383` with reason `use not permitted`, as expected before approval.

## Approval

**2027-01-01, lead decision:** MTRAG is a public Apache-2.0 dataset; all 383 rows are approved for use, external transmission and publication. The register revision `runs/H10/data/register-pilot-r1.jsonl` sets `use_ok=true`, `send_ok=true`, `redistribute_ok=true` (reviewer `lead`), SHA-256 `2897b035bb6f17d0e8f748d20edc752600ffb4cb2bc46e64d0d0913d3ec3f4e2`. The pilot `sources` stage reads all 383 rows: `rows_in=383, rows_ok=383`; `split` builds 379 groups, all in the `pilot` split.

## Pending

The B/C register (Wikimedia dumps RU/EN, Wikidata relations) and the commissioned expert tasks remain to be curated.
