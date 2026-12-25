# E10: Long-context multihop QA track (RU + EN)

[Русский](E10-longqa_ru.md) · PLAN row E10 · Spec v1.4: §7.5 (prompt overrides), §7.6 (evaluation)

Goal: reuse the itersum map-reduce core as a long-context QA engine through
the existing `extra_prompts` override mechanism — the leaf folds extract
question-relevant facts, the final fold answers. Multihop QA tests the
hierarchy's core claim (distant facts survive and get combined) with an
objective metric (exact match / F1), free of the reference-style debates that
plague summarization scoring. The library stays a summarizer: this is an
evaluation-level use of the same engine.

## Dependencies

B2/C2 (prompt rendering, fold processing), E5 (`ItersumLM`, task YAMLs),
E6 (ladder infra, EN tasks), E7 (RU corpus conventions).

## Decisions (E10-D1)

- **Scoping.** The public API keeps `summarize(text, config)`; the QA track
  adds a backward-compatible optional `question` argument
  (`summarize_async(text, config, question=None)`). The library's contract
  (§7.3) is unchanged; nothing in the out-of-scope list is touched.
- **Question placeholder.** `render_prompt` gains `question: str = ""` and the
  templates may use `{question}`; the default templates do not, so defaults
  render identically. `validate_extra_prompts` keeps rejecting unknown
  placeholders; `{question}` joins the allowed set. The question is rendered
  into **every** leaf prompt and into the final prompt — chunk N must see the
  question even though it never sees the document head.
- **Prompt packs (extra_prompts).** A QA pack overrides `system`/`leaf`/
  `final`: leaf = "extract facts relevant to the question, in ≤ {target_words}
  words"; final = "answer the question strictly from the collected facts; if
  they are insufficient, say so". Packs ship as config JSONs with provenance
  (like the fiction pack, E7-D3): `data/config_en_qwen_qa.json`,
  `data/config_ru_meno_qa.json`.
- **Task roster.** EN: the LongBench multihop QA tasks already shipped by
  lm-eval — `2wikimqa`, `hotpotqa`, `musique` (native EM/F1, published
  numbers comparable). RU: **MuLD** (`Toloka/MuLD` on the Hub) — multi-hop
  long-document QA over Russian Wikipedia articles; a local task YAML
  (json/parquet builder, the E6 longbook pattern) with native EM/F1. The
  LongBench tasks are shallow (2–8k tokens) — comparability tier; MuLD
  (~10–20k tokens, full articles) is the depth tier for RU.
- **Runner parsing.** `ItersumLM` gains a small QA-task registry: for the
  listed tasks the request context (question + document concatenated by
  `doc_to_text`) is split at the recorded separator into `(question,
  document)` and the engine is called with `question=question`. Non-QA tasks
  are untouched.
- **Metrics.** Task-native exact match / F1 reported verbatim; no ROUGE and no
  BERTScore thresholds apply to this track. The QA results live in their own
  report (`reports/E10-longqa.md`), outside the §9.2 matrix — the matrix stays
  summarization-only.
- **Honest tiering.** Results are reported per task with the document-length
  tier stated; the shallow LongBench tasks must not be presented as a deep
  stress test (the depth evidence comes from MuLD and the fiction track).

## Testable examples

1. `render_prompt("leaf", "en", extra_prompts={"leaf": "Q: {question} ... {text}"}, question="Кто?")` contains "Кто?"; the default template with `question="x"` renders exactly as without it.
2. `validate_extra_prompts` accepts `{question}`; still rejects `{unknown}`.
3. A config with a QA pack passes `SummarizerConfig` validation.
4. Engine passthrough: with a QA pack and `question`, the captured leaf and
   final completion prompts contain the question (fake transport); without
   `question` the engine renders as before.
5. `ItersumLM`: a QA request context splits into question/document at the
   registry separator; a non-QA task passes the context through unchanged;
   an unlisted task with a QA-looking context is not split.
6. Native EM/F1 aggregation on a scripted MuLD sample matches hand values.

## Acceptance (PLAN E10)

Both languages produce EM/F1 per task with the recorded prompt pack and
separator; the report states the tier and the metric definitions; no §9.2 row
is affected.
