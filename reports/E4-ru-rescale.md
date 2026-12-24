# E4 report: RU rescale baseline and live validation

Generated: 2026-12-24. Plan row E4. Spec v1.4 §7.6 (functions 3–4), table 9.

## Baseline file

- Path: `src/itersum/evaluation/data/bertscore_baseline_ru.json` (bundled with the wheel).
- mean = **0.645286**, std = **0.026319**, n_pairs = **200 000**, seed = 42.
- file sha256 = `0f34983ea47447943ce4026d7b1aeb9920798c4522da7ecc5b3b1a9bf7c43405`
- config hash (E2) = `19a82b1979dc518d968c3b61bfbd8b4ca3a3b2db2bb66ae8201279720ad23cb7`

## Corpus provenance

| Corpus | Pairs | Source | Sentence file sha256 |
|---|---|---|---|
| Gazeta | 100 000 | `IlyaGusev/gazeta`, train split, field `text`, streamed 2026-12-24; regex sentence split, filter: 15–400 chars, ≥ 3 words, Cyrillic required | `9890420951656d6dbfa654ff432a1fb5cb836b3df1ece640dbe78bd79d40fae9` (300 000 sentences) |
| Russian Wikipedia | 100 000 | articles extracted from the developer's `~/datasets/cyclic_rlhf/summary.jsonl` (query = instruction + `\n\n` + article; the corpus derives from `wikimedia/wikipedia`; the exact dump revision is not recorded in the source file — noted as a provenance limitation), extraction 2026-12-24 | `025d1bd114572413ec5aa180500ee0f364e40fe3b2ecd3b4dab22aaea22eed8f` (300 000 sentences) |

Pairs are two independently drawn sentences (seed 42); the scorer ran on a GeForce RTX 3060 (12 GB), torch 2.8.0+cu126, bert-score 0.3.13.

## Live validation (`scripts/test_bertscore_ru.py`, six control pairs)

| Layer | identical | paraphrase | unrelated | ordering |
|---|---|---|---|---|
| 20 | 1.0000 | 0.8961 | 0.6903 | OK |
| 23 | 1.0000 | 0.9336 | 0.8190 | OK |

Ordering `identical > paraphrase > unrelated` holds on both layers; layers 20/23 agree (E4 acceptance). Layer 20 stays the configured default (table 9).

## Tool-compatibility notes

- bert-score 0.3.13: the `BERTScorer` constructor kwarg is `model_type` (accepts a full HF repo id); the `model=` kwarg appeared in later releases. Recorded in the E2 spec.
- The generation initially failed because `save_baseline` did not create parent directories — fixed with a regression test (`test_save_baseline_creates_parent_directories`).

## Acceptance (PLAN E4)

Baseline file hash saved; six control pair results recorded; ordering `identical > paraphrase > unrelated` holds; L20/L23 compared — both pass.
