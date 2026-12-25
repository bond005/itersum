# F1 report: scorer distillation

[Русский](F1-distillation_ru.md) · PLAN row F1 · Spec: `specifications/F1-distillation.md`

Status (2026-12-25): the first train modules landed (`scorers/train/`:
`split.py`, `label.py`, `corpora.py`); corpus building, the positive-share
check and labeling are the next operational steps.

## 1. RuCoLA license evidence (the RU-grammar gate, F1-D1)

Checked 2026-12-24, re-verified 2026-12-25. The teacher for RU grammar is
`s-nlp/ruRoberta-large-RuCoLa-v1`.

- The RuCoLA project repository `github.com/RussianNLP/RuCoLA` carries an
  **Apache-2.0** LICENSE; the README states: "Our baseline code and
  acceptability labels are available under the Apache 2.0 license. The
  copyright (where applicable) of texts from the linguistic publications and
  resources remains with the original authors or publishers."
- The HF checkpoint card (`s-nlp/ruRoberta-large-RuCoLa-v1`) declares no
  license field — recorded as a metadata gap, not a blocker: the model is a
  fine-tune of `sberbank-ai/ruRoberta-large` (Apache-2.0) on RuCoLA labels
  (Apache-2.0), published by the same project.
- Distillation never redistributes RuCoLA sentences: only teacher outputs
  computed on our own corpora enter the training labels, so the third-party
  text-copyright clause is not triggered.
- If the authors later declare a different license for the checkpoint, the
  gate is re-evaluated.

The `grammar_ru` build reads this section as its clearance marker
(`score_teacher`'s `license_marker`), mirroring `run_med_eval.py`'s
`--allow-mimic`.

## 2. Teacher roster (F1-D1)

| model | teacher | positive class |
|---|---|---|
| grammar_en | `agentlans/snowflake-arctic-xs-grammar-classifier` (MIT) | `grammatical` (exact `id2label` match) |
| grammar_ru | `s-nlp/ruRoberta-large-RuCoLa-v1` (§1) | `acceptable` (exact `id2label` match) |
| readability_en | `agentlans/deberta-v3-base-readability-v2` (Apache-2.0) | `P = (20 − s) / 19` |
| readability_ru | D3 proxy (mean sentence length, long-word share, lexical diversity) | proxy score via monotone calibration |

## 3. Corpora (planned volumes)

≥ 200k sentences per model, mixed: Wikipedia dump sentences, LLM-generated
summaries (including weak models), synthetic tail perturbations. RU sources:
the developer's `~/datasets/cyclic_rlhf/summary.jsonl` (Wikipedia articles) and
`summary_with_responses_part.jsonl` (135k records, `bond005/meno-lite-0.2` at
`d2ae961`). EN sources: streamed `wikimedia/wikipedia` sentences with the same
pipeline. The positive share of each teacher is checked on a 5 000-sentence
sample before full labeling (20–80% window).

## 4. Progress log

- 2026-12-24: deterministic splits and Bernoulli labeling modules committed;
  corpus inventory checked.
- 2026-12-25: `corpora.py` (sentence records with provenance, corpus assembly,
  share-check sampling) and `score_teacher` (grammar / readability teachers,
  the RU-grammar license gate) landed with offline tests.
- 2026-12-25: positive-share checks on 5 000-sentence samples
  (`scripts/f1_share_check.py`, seed 42, streaming the developer's RU corpus
  files): **grammar_ru 0.760, readability_ru 0.647** — both inside the 20–80%
  window (recorded in `reports/f1-shares/`). The EN checks wait for the EN
  corpus (streamed `wikimedia/wikipedia`) and the freed endpoints.
- 2026-12-25: the synthetic tail generator landed (agreement breaks + controls,
  word salads, giant sentences, clean shorts; deterministic). The RU corpora
  were built (`scripts/f1_build_ru.py`, streamed from the developer's files):
  **grammar_ru 220 020 sentences** (wiki 160k + LLM 60k + synthetic 20),
  sha256 `6c9a13758656757a1cc9e5d2…`; **readability_ru 232 000 sentences**
  (wiki 160k + LLM 60k + synthetic 12k), sha256 `41e69dc629ac28cec073a63c…`.
  The corpus files are reproducible and stay out of git (hashes recorded
  here). Full labeling (`scripts/f1_label.py`): **readability_ru share 0.647**
  over 232k; **grammar_ru share 0.794** over 220 020 — both inside the 20–80%
  window.
- 2026-12-25: the HF Datasets commit is prepared
  (`data/f1-corpora/hf/ru/`, repo `bond005/itersum-f1-ru`): arrow data per
  config (text/p/split/label with ClassLabel names mirroring D2/D3) and an
  academic dataset card (recommended structure, slop-lint index 0.0). The
  push runs via `f1_make_dataset.py --push` (`push_to_hub`; dataset scripts
  are no longer supported by datasets ≥ 4.x).
- 2026-12-26 (final): the corpora were deduplicated across sources (F1-D5):
  the clean_shorts tail had copied the wiki share verbatim, and identical
  texts could carry contradictory Bernoulli labels (positional seed draw).
  The builders now drop later copies (first source wins) and draw
  clean_shorts from a stream holdout beyond the wiki cap. Final corpora: ru
  232 012 (share 0.639), en 276 188 (share 0.580), both in the window. The
  dataset commit for `bond005/accept` is assembled: schema text/p/split/label,
  ClassLabel unacceptable/acceptable, academic card (slop-lint index 0.0),
  and passed the local verifier `scripts/f1_verify_dataset.py` (load, schema,
  invariants, zero duplicates, split recomputation, determinism, operations,
  parquet Hub emulation). Publication via `f1_make_dataset.py --push`
  awaits the developer's confirmation.
- Next: push the dataset, spaCy TextCatBOW training in the dedicated venv,
  calibration, packaging, F2 comparison.
