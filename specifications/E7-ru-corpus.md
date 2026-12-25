# E7: Russian evaluation corpus (Gazeta sample + 20 legal documents)

[Русский](E7-ru-corpus_ru.md) · PLAN row E7 · Spec v1.4: §9.1 (table 12), §9.2 (RU thresholds)

Goal: freeze the RU evaluation track — a Gazeta sample plus 20 legal documents of 20–80k tokens each, with human-written references (two annotators, a third adjudicates) — and define Cyrillic ROUGE preprocessing with nonempty-match checks before any run.

## Dependencies

E1 (paired harness), E2 (metrics, ROUGE preprocessing), E9 (thresholds); §9.2 baseline definition.

## Decisions (E7-D1)

- **Gazeta sample.** 50 articles of ≥ 2k tokens from `IlyaGusev/gazeta`, pinned by revision, seed 42, selected deterministically (the first 50 streamed rows matching the threshold, tokens counted with tiktoken cl100k_base — measured 2026-12-24: Gazeta articles top out at ~2.6k tokens, so an 8k threshold would be empty); IDs and revision recorded in `data/gazeta_sample.meta.json`. **References (revision 2026-12-24):** the dataset's own editorial `summary` field serves as the gold reference for each article — the originally planned human annotation round for Gazeta is dropped (the field was verified on the pinned revision: abstractive editor summaries of ~70–100 tokens). The frozen sample carries the `summary` field; `run_ru_eval.py` reads `reference` with a `summary` fallback.
- **Legal documents.** 20 documents of 20–80k tokens each from *official public sources* (court decisions and federal acts published by state authorities) — official documents carry no exclusive copyright; per-document provenance (source URL, retrieved date, kind, rights note) is recorded in the manifest. Texts are committed under `data/ru-corpus/legal/`.
- **Annotation protocol.** For each document two independent annotators write an abstractive RU reference of ≤ 350 words (factual only, no evaluation commentary); a third adjudicator resolves disagreements and produces the final reference. Revision 2026-12-24: the original "≤ 500 tokens" cap was replaced by a word cap — the first annotator instruction miscommunicated the token→word equivalence (the measured ratio is ≈ 2.1 cl100k_base tokens per RU word, so 500 tokens ≈ 240 words, not the instructed 250–350). All token-based checks use the pinned cl100k_base counter (350 words ≈ 740 tokens), the same counter as the corpus ranges and the Gazeta threshold. Completeness check: every document has exactly two raw annotations plus one final reference; annotation IDs are recorded. Separation from calibration: the D3 RU-readability calibration corpus must be disjoint from this corpus — checked as a report checklist item.
- **Cyrillic ROUGE preprocessing.** E2 gains `preprocess_for_rouge(text, lang)` (decision E2-D2): for `lang="ru"` — lowercase, collapse whitespace, strip punctuation (keep letters and digits), so matches are nonempty; for `lang="en"` — identity (EN numbers must stay comparable with published ROUGE). Applied by `compute_metrics` for the rouge metrics only, never for BERTScore. Additionally the RU scorer uses a Unicode-preserving tokenizer: rouge_score's stock tokenizer strips everything outside `[a-z0-9]` — Cyrillic included — which would empty all RU matches (verified F1 = 0.0 on identical Cyrillic pairs).
- **Nonempty-match check.** Before a run, a self-test computes ROUGE on an identical RU pair and fails the run if preprocessing produces zero matches or rouge-1 F1 < 1.0.
- **Runner.** `scripts/run_ru_eval.py`: reads the manifest, runs E1's paired harness over both sub-corpora, writes `ru_results.jsonl` and the Markdown report (E9 consumes it).

## Decision (E7-D3): the fiction sub-corpus as a task-focused track (2026-12-25)

- **Corpus.** Public-domain Russian novels (authors deceased ≥ 70 years; e.g. Tolstoy, Dostoevsky, Gogol, Turgenev, Goncharov, Leskov), whole texts from **ru.wikisource**; per-document provenance (URL, edition/revision, retrieval date, rights note) in the manifest. Token sizes run far above the legal tier (up to ~500k cl100k tokens) — the hierarchy is exercised harder than anywhere else in the RU track.
- **References.** Plot summaries from RU Wikipedia articles («Сюжет» sections), CC BY-SA with provenance — the standard book-summarization convention; the references define a *plot* summary, not a general summary of the text.
- **Task formulation (plot retelling).** The fiction track is a **task-focused variant**: a dedicated RU prompt pack (via `extra_prompts`: `system`/`leaf`/`final`) instructs the model to retell the storyline — events in chronological order, omit style analysis, digressions and commentary; no per-book content hints. The **same pack drives both arms** of the E1 paired harness, so the truncated-head baseline is instructed identically — the comparison measures plot coverage of the whole text against plot coverage of the head, which is exactly the "smeared semantics" hypothesis. Results generalize to plot-retelling summarization only, not to general RU summarization; the scoping is recorded in the fiction report.
- **Alignment rationale.** Matching the task wording to the reference type keeps the metric honest: a generic-summary prompt against plot references would measure prompt/reference mismatch rather than summarization quality (the QMSum query-focused precedent).
- **Runner integration.** The fiction documents enter `run_ru_eval.py` as a second manifest (separate `data/ru-corpus/fiction/` tree and manifest file); the prompt pack ships as a config JSON with provenance recorded in the manifest.

## Testable examples

1. Cyrillic preprocessing: "Мама мыла РАМУ!!!" → "мама мыла раму"; two case/punctuation variants of the same sentence → identical output; an empty result → rouge-1 F1 = 0 handled without crash.
2. Nonempty-match self-test: identical RU pair → rouge-1 F1 = 1.0 and nonempty matches; the guard rejects a run where preprocessing is identity (no matches possible on a test pair without letter overlap).
3. Manifest validation: duplicate IDs, a document shorter than the tier minimum, a missing reference, or a provenance record without URL → the manifest loader fails with the offending ID.
4. Disjointness checklist: the report builder refuses to emit the final report until the calibration-disjointness checkbox is true.

## Acceptance (PLAN E7)

Verify annotation completeness, rights and separation from calibration. Define Cyrillic ROUGE preprocessing and test nonempty matches before running.
