# F1: pairwise grammatical acceptability judge (RU + EN)

[Русский](F1-distillation_ru.md) · PLAN row F1 · Spec v1.4: §7.4.1, §8 (extras)

Goal: one distilled model that ranks candidate summaries by grammatical
acceptability — `bond005/gte-accepter`, a fine-tuned
`Alibaba-NLP/gte-multilingual-reranker-base`. The model consumes a pair of
texts and predicts which is grammatically better; the pipeline uses it for
candidate selection. Labels come **only** from the D2 grammar teachers via
Bernoulli sampling (no human ratings, no LLM judges).

## Dependencies

D2 (grammar teachers, exact `id2label` positive class), D4 (the selection
loop that consumes the judge), the published dataset `bond005/accept`.

## Decisions (F1-D1): license gate and teachers

- **License gate.** EN grammar `agentlans/snowflake-arctic-xs-grammar-classifier`
  (MIT) and `Alibaba-NLP/gte-multilingual-reranker-base` (Apache-2.0) are
  clean. **RuCoLA is cleared with recorded evidence** (checked 2026-12-24):
  the project repository `github.com/RussianNLP/RuCoLA` carries an Apache-2.0
  LICENSE; the README states that the baseline code and acceptability labels
  are Apache-2.0 while the copyright of sentence texts from linguistic
  publications remains with the original authors. The HF teacher card
  (`s-nlp/ruRoberta-large-RuCoLa-v1`) lacks the license field — a metadata
  gap, not a blocker: distillation never redistributes RuCoLA sentences, only
  teacher outputs computed on our own corpora. If the authors later declare a
  different license for the checkpoint, the gate is re-evaluated.
- **Teachers.** RU grammar: `s-nlp/ruRoberta-large-RuCoLa-v1`; EN grammar:
  `agentlans/snowflake-arctic-xs-grammar-classifier`. The arctic-xs-on-RU ban
  (AGENTS.md invariant) stands. **Readability is not distilled** (F1-D20): the
  RU proxy is length-dominated (ρ(words, r) = −0.884, nearly orthogonal to
  grammar), the EN teacher was de facto constant — the distillation target is
  the grammar score alone for both languages. The runtime readability scoring
  (D3) is untouched.

## F1-D3: the dataset `bond005/accept`

- **Publication.** Published on the Hub as `bond005/accept`, revision
  `b5e7e7fae102394c53feca99bcf27781fd3e4418`: `ru` config 116 579 rows,
  `en` config 101 019 rows; positive share 0.636 / 0.668; balance seed
  20261231. The card declares the configs (script-less datasets).
- **Sources (mixed per language).** (a) Wikipedia dump sentences extracted
  with the developer's sentence pipeline (dump revision recorded); (b)
  LLM-generated summaries over real documents from several models,
  deliberately including weak ones (provenance per file: model, generation
  settings, seed; sha256 at build time); (c) targeted synthetic perturbations
  covering the score tails. No deterministic synthetic tails (F1-D7).
- **Invariants.** Schema `text/p/split/label` with `ClassLabel`
  unacceptable/acceptable; zero duplicates; split recomputation determinism;
  per-bin class shares equal the global share; length-only and source-only
  classifiers at the base rate or within the documented band; the verifier
  (load, schema, invariants, duplicates, split recomputation, determinism,
  length/source bands) passes before publication.
- **Splits.** Training and holdout are disjoint, split by a deterministic
  seed-salted hash of the sentence so reruns reproduce the split even after
  corpus additions. The holdout carries the F2 acceptance metrics.

## F1-D22: the pairwise reranker student

- **Backbone.** `Alibaba-NLP/gte-multilingual-reranker-base` (306M params,
  8192-token context, 75 languages, Apache-2.0, pretrained scalar judgment
  head via `AutoModelForSequenceClassification`, native `transformers>=5.18`
  without `trust_remote_code`).
- **Formulation.** Pairwise preference over input packing
  `(instruction ∥ text_A, text_B)` in the reranker's (query, passage) shape;
  the logit is trained with BCE against the soft preference target
  `P(B≻A) = σ((p_B − p_A)/T)`, `T = 0.15`; **both orders** are trained
  (symmetry). Pairs are sampled within a language from the grammar-only pool
  scores; near-ties soften automatically. Soft preference targets damp
  teacher noise instead of amplifying it through a threshold. The task is
  comparative: the pipeline selects the best of N candidates, so the judge
  ranks pairs, not absolute scores.
- **Instruction.** The fixed language-matched instruction frames the task as
  comparing the grammatical acceptability of two arbitrary texts (F1-D22b):
  "Какой из двух текстов грамматически лучше?" / "Which of the two texts is
  grammatically better?". Training and evaluation instructions are identical.
- **Input contract.** The pair layout is produced by the tokenizer: the pair
  separator (`</s></s>`) and the closing token come from the XLM-R pair
  convention of the backbone, never from string concatenation.
- **Training.** Streaming pairs (on-the-fly sampling, virtual epochs), fixed
  budget without early stopping, max_length 2048 with forward chunking
  (production-length summary pairs exceed 768/2048), per-epoch logs with
  flushes. Launch policy (F1-D22a): long jobs run under SLURM or
  setsid+nohup with a recorded PID; checkpoints live in persistent project
  directories, never `/tmp`.
- **Release.** [bond005/gte-accepter](https://huggingface.co/bond005/gte-accepter):
  the checkpoint repacked with the native `"gte"` config (no
  `trust_remote_code`, transformers ≥ 5.23); weights copied unchanged; the
  card is self-contained (task, pairwise-vs-pointwise rationale, usage,
  metrics, limitations).
- **Measured (corrected holdout, general-text instruction).** RuCoLA holdout
  **0.7426** (Syntax 0.739, Hallucination 0.778, Morphology 1.000, Semantics
  0.698); Bradley–Terry ranking agreement with the teacher pools: RU **0.5693**,
  EN **0.7363**; candidate tournaments (K=4): RU top-1 0.5333 / worst-pick
  0.0699, EN top-1 0.7500 / worst-pick 0.0144.
- **Base-model baseline.** The unfine-tuned base is chance-level (BT-ρ 0.018
  RU / 0.006 EN; tournament top-1 ≈ 0.25 at K=4) and, additionally, does not
  compare the texts at all: its logits are negative in both orders on all
  holdout pairs (AB/BA means −2.66/−2.69, corr +0.46), so a fixed-order
  protocol would trivially reward it — a protocol artifact. The fine-tuned
  model is a genuine judge: AB −1.27 / BA +1.19, corr(AB, BA) −0.97.

## Retired: the pointwise spaCy pipeline

The pointwise student pipeline (spaCy TextCatBOW/attention students, sentence
labels, calibration, wheel packaging; F1-D3..D19, F1-D21) is **retired** by
F1-D22. Its builders, training code and comparison harness were removed from
the repository; the history stays in git, and the dataset provenance remains
in the published card and the reports. `scoring.backend="spacy"` was removed
from the library configuration (B1, D4).

## Module contracts

- `scripts/f1_build_pairs_d22.py` — pair builder: reads the grammar-only pool
  scores, samples pairs within a language, writes `(instruction, A, B, target)`
  with the soft preference target and both orders.
- `scripts/f1_train_reranker_d22.py` — streaming fine-tune of the reranker:
  fixed budget, virtual epochs, per-epoch logs with flush, checkpoint policy.
- `scripts/f1_reranker_eval_d22.py` — evaluation harness: RuCoLA holdout,
  BT-ρ against the pools, candidate tournaments (top-1, worst-pick), the
  order-sensitivity check (AB vs BA means and correlation).

## Edge cases

- Empty or near-empty texts are excluded from pairs.
- Identical texts form near-tie pairs (soft target ≈ 0.5) and must not be
  over-represented.
- The instruction must be applied at inference exactly as in training; a
  wrong prefix degrades the judge by 0.19–0.27 (measured).
- Evaluation reports both orders; a protocol that fixes one order is
  rejected (the base model passes it by accident).

## Testable examples

1. Pair builder: for `p_A = 0.9`, `p_B = 0.6`, `T = 0.15` the target
   `P(B≻A) = σ(−2)` ≈ 0.119; both `(A, B)` and `(B, A)` appear with
   complementary targets.
2. Symmetry: the training batch contains each sampled pair in both orders.
3. Eval harness: BT-ρ = 1 for a judge that always ranks the higher-p teacher
   correctly; −1 for the reverse; tournaments at chance for random ranks.
4. The released model loads natively (`trust_remote_code` off) and applies the
   recorded instruction.

## Acceptance (PLAN F1)

Licenses, sources, versions, seeds, dataset and weight hashes are recorded.
Training and acceptance sets are disjoint. The published model passes the
holdout and tournament checks above.
