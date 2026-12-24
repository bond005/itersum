# D2: Grammar scoring

[Русский](D2-grammar_ru.md) · PLAN row D2 · Spec v1.4: §7.4, appendix A

Goal: `scoring/grammar.py` with a lazy, cached `GrammarScorer` for the Hugging Face backend: EN `agentlans/snowflake-arctic-xs-grammar-classifier`, RU `s-nlp/ruRoberta-large-RuCoLa-v1`. The positive class is selected strictly via the model's `config.id2label` (exact label equality, never substring search). The scorer's language is the **text** language, passed explicitly, independent of the prompt language. Models load lazily (only when scoring is actually used) and run in a thread pool off the asyncio loop.

## Dependencies

- B1 (config validation already rejects `grammar_model_ru = agentlans/*`; kept), C1 (`split_sentences`), A2.
- The `transformers`/`torch` imports live inside the load path: the base install never imports them (A3/B5 guards stay green). The `[scoring]` extra provides them.
- D4 (later) wires the scorer into candidate selection; the spacy backend is F-stage.

## Decisions (D2-D1)

- **Positive label registry.** The positive label name per model is an explicit registry: `agentlans/snowflake-arctic-xs-grammar-classifier → "grammatical"`, `s-nlp/ruRoberta-large-RuCoLa-v1 → "acceptable"`. At load, the name must be present in `model.config.id2label.values()` by exact equality; otherwise `InvalidConfigError`. The per-sentence score is taken from the pipeline output entry whose `label` equals the positive name exactly (the pipeline is called with `top_k = len(id2label)`, so all classes are present). No substring matching anywhere.
- **Mean over sentences.** The candidate is split with `split_sentences`; empty sentences are dropped; the score is the mean of the positive-class probabilities over the remaining sentences. For a candidate without sentences the whole text is scored as one unit.
- **Language.** The constructor takes the text language explicitly (`"ru"` / `"en"`; anything else raises `InvalidConfigError`); `"ru"` uses `grammar_model_ru`, `"en"` uses `grammar_model_en`. Prompt language is irrelevant here.
- **Lazy + cached + threaded.** Constructing the scorer imports nothing heavy. The first `score()` loads the pipeline via `asyncio.to_thread` (exactly once); inference also runs via `asyncio.to_thread` with `batch_size=32`, `max_length=512`, `truncation=True`. Scores are cached by the SHA-256 of the text.
- **Unknown models.** A configured model name outside the registry raises `InvalidConfigError` (the scorer cannot know its positive class without the registry).

## Testable examples

1. Lazy loading: constructing `GrammarScorer` does not import `transformers`; two `score()` calls trigger exactly one pipeline load.
2. Exact positive-label matching: pipeline output per sentence lists `ungrammatical` before `grammatical`; the score uses `grammatical` (0.9), not the first entry — the substring trap (`grammatical` inside `ungrammatical`) is covered.
3. RU: `language="ru"` loads `grammar_model_ru` and uses the `"acceptable"` label from `id2label` (`unacceptable` listed first).
4. Language routing: `language="en"` loads `grammar_model_en`; the loaded model names are captured by a fake factory.
5. Unknown model name → `InvalidConfigError`.
6. `language="de"` → `InvalidConfigError`.
7. Mean: two sentences with positive scores 0.9 and 0.5 → `0.7`; empty sentences are dropped.
8. Cache: the same text scores once; a different text calls the pipeline again.
9. Thread pool: the fake pipeline records its thread; it differs from the test's thread.
10. Config guard kept: `grammar_model_ru="agentlans/anything"` raises `InvalidConfigError` (B1).
11. Model test (marker `model`): RU pair «Мама мыла раму.» / «Мама мыть рама.» and an EN pair score the grammatical variant strictly higher (Appendix A).

## Acceptance (PLAN D2)

Check grammatical and erroneous pairs from Appendix A, `grammatical` vs `ungrammatical`, and rejection of `grammar_model_ru = agentlans/*`.
