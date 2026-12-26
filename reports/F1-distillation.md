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
  clean_shorts from a stream holdout beyond the wiki cap.
- 2026-12-26 (length and source invariance, F1-D6/D7): the local verifier
  caught a length shortcut (EN 3–4-word bin at 13% positive, 61+-word tail
  at 8.5%, monotone share gradient; KS 0.31; log-length-only accuracy 0.636
  vs 0.580 base rate) and a source shortcut (EN word_salads 1.3% positive
  over 29k rows; synthetic block near-deterministic; source-only accuracy
  0.715). The dataset now: drops rows over 60 words, removes word_salads and
  clean_shorts, emits minimal agreement pairs (three grammatical templates
  per broken one) protected from length trimming, and flattens every
  word-count bin to the global share. Final configs: **ru 190 516 rows,
  share 0.654** and **en 146 062 rows, share 0.728**; per-bin shares equal
  the global share, KS between class length distributions 0.012 (ru) /
  0.035 (en), length-only and source-only classifiers at the base rate or
  within the documented band. Schema text/p/split/label, ClassLabel
  unacceptable/acceptable, academic card (slop-lint index 0.0), and the
  verifier passes all gates (load, schema, invariants, zero duplicates,
  split recomputation, determinism, operations, parquet Hub emulation,
  length band, source band). Publication via `f1_make_dataset.py --push`
  awaits the developer's confirmation.
- 2026-12-26 (published): `bond005/accept` is live on the Hub with the
  `ru` (190 516) and `en` (146 062) configs and the dataset card. The
  round trip was verified end to end: `load_dataset("bond005/accept",
  config)` returns the exact local composition (row-wise sha256 match),
  and the configs are declared in the card metadata (script-less
  datasets).
- 2026-12-26 (F1-D9, training environment): the dedicated venv
  `/tmp/opencode/f1-spacy-venv` (Python 3.12.3, spaCy **3.8.21**, sklearn
  1.10.0, `spacy-lookups-data`, `pymorphy3`) was created. The spaCy model
  packages are **not on PyPI at all** (neither `en_core_web_md` nor the
  hyphenated `en-core-web-md` resolve; current spaCy ships models via
  GitHub releases only, and GitHub is blocked in this network). The base
  pipelines were therefore copied from the developer's conda environment
  `env_for_vllm` (official wheels, spaCy 3.8.16) into the venv with their
  hashes recorded: `en_core_web_md` 3.8.0 (684 830 floret vectors, 38 MB)
  sha256 `05cc56d9…db49`; `ru_core_news_md` 3.8.0 (500 002 vectors, 52 MB)
  sha256 `293e0edf…3591c`. Both load under spaCy 3.8.21 (the RU one needs
  `pymorphy3` for its lemmatizer).
- 2026-12-26 (F1-D9, model-marked tests): the real determinism gate passed
  in the venv — two trainings of a 300-sentence smoke yield byte-identical
  model directories — and the pipeline structure test passed (base
  components intact, `textcat` with the ClassLabel labels, round-trips
  through `to_disk`/`spacy.load`).
- 2026-12-26 (F1-D9, smoke gate): the 5 000-sentence smoke (4 000 train,
  10 iterations, RU) was run twice via `scripts/f1_train.py --limit 5000`
  — byte-identical model directories, sha256 `1e2bff01…b2ecca`, ~26 s per
  run. The full training (both languages) runs against the pinned dataset
  revision `5f4cda33…f58a` of `bond005/accept`. Cosmetic warning recorded:
  spaCy `[W036]` from the base pipeline's attribute ruler (no patterns) —
  does not affect the textcat.
- 2026-12-26 (F1-D10, input-type balance): the dataset configs were
  rebalanced 1:1 by input type — the sentence share is deterministically
  downsampled to the summary share's size (ru 31 966 / 31 966, en 5 081 /
  5 081 rows). Balance seeds 20261226–20261230 failed verifier gates (the
  source-band edge for `llm_summaries`, the Bernoulli consistency check on
  the small EN sample, a short length bin); **20261231 passes every gate**
  for both languages and is the recorded seed. The dataset is republished
  (new pinned revision), the card gains a "sentences / summaries" column,
  and both students are retrained on it — the earlier imbalanced RU student
  is superseded. Ordering note: the first balanced push happened before
  local verification and had to be redone; the verified order is now
  build → verify → push (the project rule).
- Next: pack the wheels from the retrained students, install them into the
  training venv, run the F2 comparison, write the F2 report.
