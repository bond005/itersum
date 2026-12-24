# F1: spaCy scorer distillation (four TextCatBOW models)

[Русский](F1-distillation_ru.md) · PLAN row F1 · Spec v1.4: §7.4.1, §8 (extras)

Goal: replace the slow transformers teachers of the scoring subsystem with four
distilled spaCy models — `grammar_ru`, `grammar_en`, `readability_ru`,
`readability_en` — shipped as separate PyPI packages `itersum-scorers-ru` /
`itersum-scorers-en`. Labels come **only** from the D2/D3 teachers via
Bernoulli sampling (no human ratings, no LLM judges); §7.4.1: spaCy
`TextCategorizer` accepts hard 0/1 labels, so pseudo-labels are Bernoulli
samples, never soft scores.

## Dependencies

D2 (grammar teachers, exact `id2label` positive class), D3 (readability
teachers, RU proxy), E4 (Wikipedia sentence pipeline, baseline provenance),
A3 (packaging), F2 (the comparison that decides publication).

## Decisions (F1-D1)

- **Teachers.** EN grammar: `agentlans/snowflake-arctic-xs-grammar-classifier`
  (MIT). EN readability: `agentlans/deberta-v3-base-readability-v2`
  (Apache-2.0), 1–20 scale inverted. RU grammar: `s-nlp/ruRoberta-large-RuCoLa-v1`.
  RU readability: the D3 proxy heuristic (mean sentence length, share of long
  words, lexical diversity) — the teacher is the validated proxy itself.
- **License gate.** Arctic-XS (MIT) and DeBERTa (Apache-2.0) are clean.
  **RuCoLA is cleared with recorded evidence** (checked 2026-12-24): the
  project repository `github.com/RussianNLP/RuCoLA` carries an Apache-2.0
  LICENSE and the README states that the baseline code and acceptability
  labels are Apache-2.0, while the copyright of sentence texts from
  linguistic publications remains with the original authors. The HF teacher
  card (`s-nlp/ruRoberta-large-RuCoLa-v1`) lacks the license field — recorded
  as a metadata gap, not a blocker: the model is published by the same
  project, and distillation **never redistributes RuCoLA sentences** — only
  teacher outputs computed on our own corpora enter the training labels, so
  the third-party text-copyright clause is not triggered. The evidence chain
  (repository, LICENSE, README quote, HF card state) goes into the first
  section of the F1 report. If the authors later declare a different license
  for the checkpoint, the gate is re-evaluated.
- **Corpora (per model, ≥ 200 000 sentences, mixed):**
  (a) Wikipedia dump sentences (RU for the RU models, EN for the EN models)
  extracted with the developer's sentence pipeline; the dump revision is
  recorded — the E4 baseline file is not reused silently (its source file does
  not record the exact revision; see the provenance decision below).
  (b) LLM-generated summaries from `summary_with_responses*.jsonl` (the
  developer's pipeline: several models including weak ones, real documents) —
  summaries score differently from encyclopedia text and move the positive
  share toward the 20–80% window (grammar: encyclopedia ≈ 1; RU readability:
  encyclopedia scores low, short summaries high).
  (c) Targeted synthetic perturbations covering the score tails: for grammar —
  agreement/case/agreement-breaking edits and their controls; for readability —
  degenerate texts (word salad, giant sentences) and clean short texts.
  Exact mixing is tuned per model so the pre-label positive share lands in
  20–80%.
- **Corpus inventory (checked 2026-12-24).** RU article source:
  `~/datasets/cyclic_rlhf/summary.jsonl` (1.95M records, `{system, query}` —
  the query carries the instruction and the Wikipedia article, as in the E4
  baseline extraction). RU LLM summaries:
  `~/datasets/cyclic_rlhf/summary_with_responses_part.jsonl` (135k records,
  `{system, query, response}`) — **legacy, no model identity in the file**;
  it stays optional (usable only with the limitation recorded), because the
  multi-model generation below replaces it with provenance-clean files. EN
  sources: sentences streamed from `wikimedia/wikipedia` (EN, version
  recorded) with the same extraction pipeline.
- **Multi-model summary generation (F1-D2, proposed by the developer
  2026-12-24).** To get style- and quality-diverse summaries — and to close
  the provenance gap — responses are generated over a **deterministic sample**
  of the instruction corpus (fixed seed; 150–250k articles per language, tuned
  so that sentence-splitting yields the needed volume) by several models,
  deliberately including at least one weak one. RU roster (live endpoints):
  meno-lite-0.2, ruadapt-7B, t-pro, giga31. EN roster: qwen2.5-7b (the E6
  ladder model), qwen3-8b, gemma4, qwen3.5-35b, t-pro. EN instructions:
  the same pipeline personas/instructions translated to English over EN
  Wikipedia articles. Each model writes its own JSONL
  (`summary_responses_<model>.jsonl`) with model, generation settings and
  seed recorded; sha256 per file at build time. Generation runs after the E6
  ladder releases the endpoints, so as not to collide with live evaluations.
  The E6 ladder outputs remain an additional EN source with full provenance.
- **Positive-share check.** Before full labeling, a 5 000-sentence sample is
  scored by the teacher; the Bernoulli-positive share must be within 20–80%.
  Outside the range the corpus mix is adjusted and the check rerun; a model
  that cannot be brought into range is reported, not trained. The share and
  the teacher's expected skew direction are recorded per model.
- **Bernoulli labeling.** Grammar teachers give `P(positive)` directly from
  the positive class of `config.id2label` (D2 rule: exact label match, never
  substring search). EN readability: `score s ∈ [1, 20]` → `P(positive) =
  (20 − s) / 19`. RU readability proxy: the continuous proxy score is mapped
  to `P(positive)` by a monotone calibration fitted so that the sample
  positive share is within the window (the mapping is recorded with the
  model). Each sentence is then labeled `round(Bernoulli(P))` with a fixed
  per-model seed. Teacher soft scores may be saved for F2 diagnostics but
  never enter training.
- **Splits.** Training / calibration / acceptance are disjoint, split by a
  deterministic hash of the sentence (seed-salted), so reruns reproduce the
  same split even after corpus additions. Calibration maps the student's raw
  textcat scores to probabilities; acceptance holds the final F2 metrics.
  All three sets stay within one model's corpus (no cross-model leakage via
  shared Wikipedia sentences is possible across languages by construction;
  the split hash is salted per model anyway).
- **Wikipedia provenance.** Preferred: re-extract from the
  `wikimedia/wikipedia` dump with the revision recorded. If the dump is not
  re-fetchable locally, the E4-extracted sentences may be used with the
  provenance limitation documented and recorded in the model metadata and the
  F1 report. Wikipedia is CC BY-SA: provenance is recorded and share-alike
  applies to the published student weights (PLAN F decision).
- **Training toolchain.** A separate workspace `scorers/` in the repository:
  two package directories (`scorers/ru`, `scorers/en`) with their own
  `pyproject.toml` (the future `itersum-scorers-ru` / `itersum-scorers-en`
  wheels), plus `scorers/train/` scripts (corpus build, labeling, training,
  calibration, packaging). Training runs in a dedicated venv with spaCy 3.x
  (the base project venv stays spaCy-free; spaCy remains optional for the
  library itself).
- **Model format.** spaCy pipelines with `textcat` (TextCatBOW, exclusive
  classes) on top of the language's tokenizer; the trained model plus the
  calibration mapping and the metadata JSON (versions, seeds, corpus hashes,
  teacher model revisions, positive share, provenance) ship in the wheel.
  The label schema (`grammatical`/`ungrammatical`, `readable`/`unreadable`)
  mirrors D2/D3 exactly so the library can call the student without changes.

## Module contracts (scorers/train/)

```python
# corpora.py — корпус предложений с провенансом
class SentenceRecord:
    text: str
    source: str          # "wikipedia" | "llm_summaries" | "synthetic"
    provenance: dict     # источник, ревизия/модель-генератор, дата

def build_corpus(model: str, config: CorpusConfig) -> list[SentenceRecord]
    # RU/EN Википедия + summary_with_responses + синтетика; >= 200k предложений

# label.py — разметка Бернулли от учителя
def score_teacher(model: str, sentences: list[str], batch: int) -> list[float]
    # P(positive) по учителю; для RU-читабельности — прокси + калибровочное отображение
def bernoulli_labels(probs: list[float], seed: int) -> list[int]

# split.py — детерминированные непересекающиеся сплиты
def split_records(records, seed) -> Splits  # train/calibration/acceptance по хэшу

# train.py — обучение TextCatBOW и калибровка
def train_model(model, splits, config) -> TrainedModel   # spaCy train + calibration map

# pack.py — сборка пакета
def build_package(model, trained, metadata) -> Path      # wheel для PyPI
```

## Edge cases

- Teacher inference failure (OOM, missing weights): the labeling step aborts
  and reports; no partial corpus is trained on.
- Sentences longer than the teacher's limit are truncated for scoring only
  (the training text stays whole; spaCy handles length at training time).
- Empty or whitespace-only sentences are dropped before labeling and counted.
- The positive-share check fails repeatedly → the model is reported as
  not-ready, never silently trained.
- The RU-grammar gate: any attempt to build `grammar_ru` without the recorded
  license-evidence section in the F1 report fails with a clear message (like
  `run_med_eval.py`'s `--allow-mimic`).

## Testable examples

1. Bernoulli labeling: `P=0` → all zeros, `P=1` → all ones, `P=0.5` with a
   fixed seed reproduces the exact same label vector.
2. Split determinism: two runs over the same records produce identical
   train/calibration/acceptance sets; the sets are pairwise disjoint; rerunning
   after appending new records keeps previously assigned records in their
   original sets.
3. Positive-share gate: a fake teacher with a 95%-positive distribution is
   rejected; one with 60% passes.
4. License gate: building `grammar_ru` without the clearance marker raises;
   with it, proceeds.
5. Readability mapping: `s=20 → P=0`, `s=1 → P=1`, monotone between.
6. Packager: the wheel contains the model, the calibration mapping and the
   metadata; the metadata hash matches the corpus hash recorded at build time.

## Acceptance (PLAN F1)

Save versions, seeds, dataset and weight hashes. Verify training, calibration
and acceptance sets are disjoint. The RU-grammar model ships with the recorded
license evidence (Apache-2.0 repository, third-party text caveat).
