# E2: Evaluation metrics module `itersum.evaluation`

[Русский](E2-metrics_ru.md) · PLAN row E2 · Spec v1.4: §7.6, table 9

Goal: `evaluation/metrics.py` exports `compute_metrics(candidates, references, lang, metrics, ...) -> dict` with ROUGE-1/2/L (`rouge_score`, stemmer, F1) and BERTScore per table 9: RU `ai-forever/ru-en-RoSBERTa` layer 20; EN default `microsoft/deberta-xlarge-mnli` layer 18; fast EN `roberta-large` layer 17. Scorers load lazily; per-pair scores cache by (candidate, reference, metric, config hash); the config hash is exported and must appear in every report and cache key.

## Dependencies

- Extras already declared in pyproject: `[eval]` (bert-score ≥ 0.3.13, rouge-score ≥ 0.1.2). A3 packaging: `evaluation/*` is excluded from coverage like the rest of the offline module. B4 storage patterns for the disk cache.

## Decisions (E2-D1)

- **Signature.** `compute_metrics(candidates, references, lang, metrics=("rouge-1", "rouge-2", "rouge-l", "bertscore"), *, berts_config=None, per_pair=False, cache_dir=None, windowed=True) -> dict[str, float | list[float]]`. `windowed` enables the E3 long-output routing for BERTScore.
  - `candidates` / `references`: `str` or `Sequence[str]`. Equal-length sequences → paired (i ↔ i). Scalar candidate + sequence of references → mean over references. Any other combination → `ValueError` (data error, not a config error).
  - Return: flat means (float) per requested metric; with `per_pair=True` lists aligned with the pairs instead.
- **ROUGE.** `rouge_score.rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)`, F1 reported (precision/recall available in the per-pair detail). The stemmer matches cnn_dailymail's implementation. For `lang="ru"` a Unicode-preserving tokenizer replaces the stock one: rouge_score's default strips everything outside `[a-z0-9]`, including Cyrillic, so RU matches would be empty (verified: F1 = 0.0 on identical Cyrillic pairs); Porter stemming is disabled for RU (English-only stemmer, and both sides of a pair share the pipeline). ROUGE numbers are comparable per task only and are never averaged with py-rouge / rougeLsum numbers of other tasks (E5, E9). **E2-D3 (2026-12-25):** the RU tokenizer stems with the Russian Snowball stemmer (`snowballstemmer`, pure Python, `[eval]` extra) — both sides of a pair symmetrically, so inflected word forms (`книга/книги/книгой → книг`) count as matches. EN is unchanged (Porter via `use_stemmer=True`). The ROUGE cache tag (`_ROUGE_IMPLEMENTATION`) is bumped to `rouge-score:3`, so pre-stemming RU values are never reused.
- **BERTScore configurations (table 9).** `lang` resolves the default `BertsConfig(model, num_layers, rescale_with_baseline=False, baseline_path=None)`: ru → `ai-forever/ru-en-RoSBERTa`, layer 20; en default → `FacebookAI/roberta-large-mnli`, layer 19; fast EN is requested explicitly with `BertsConfig(model="roberta-large", num_layers=17)`. The EN default **deviates from table 9** (`microsoft/deberta-xlarge-mnli`, layer 18): bert_score's own `model2layers` pins roberta-large-mnli at 19, and the deberta revision bert_score pins ships a legacy `.bin` checkpoint plus a tokenizer with `model_max_length=1e30` — both break modern torch/transformers (verified 2026-12-24: `UnpicklingError` under `weights_only=True`, `OverflowError` in `encode()`). Quality difference is insignificant per bert_score's own data. The deviation is recorded in PLAN. The model and layer are passed to `bert_score.BERTScorer` as `model_type` + `num_layers` (the signature verified in bert-score 0.3.13: `model_type` accepts a full HF repo id; the `model=` kwarg appeared in later releases — do not use it).
- **Language routing.** `lang ∈ {"ru", "en", "auto"}`; `"auto"` reuses the scoring rule (`config.detect_language`): ≥ 30% Cyrillic letters among alphabetic characters → ru, otherwise en. Anything else → `InvalidConfigError`.
- **Config hash.** `bertscore_config_hash(berts_config, lang) -> str` = sha256 over canonical JSON of `(model, num_layers, rescale_with_baseline, sha256 of the baseline file if one is used, otherwise null)`. Every report and every cache key includes it. Changing the layer yields a different hash → different cache keys → previously cached scores are not reused (scores invalidated).
- **Cache.** Disk cache keyed by sha256(candidate, reference, metric, config_hash) → float, stored as JSON. Default dir `~/.cache/itersum/eval-cache`, overridable by the `cache_dir` argument or the `ITERSUM_EVAL_CACHE` environment variable. Hits skip the scorer entirely; ROUGE is cheap but cached uniformly for idempotent replays.
- **Lazy, optional imports.** `bert_score` and `rouge_score` are imported inside functions; a missing package raises `ImportError` naming the `itersum[eval]` extra (mirrors D4's guard).
- **No runtime coupling.** Nothing under `itersum/` (runtime) imports `itersum.evaluation`.

## Testable examples

1. RU routing: `lang="ru"` → the stubbed scorer factory receives `ai-forever/ru-en-RoSBERTa` and `num_layers=20`; no EN model is constructed.
2. EN routing: default → `microsoft/deberta-xlarge-mnli`, layer 18; `berts_config=BertsConfig(model="roberta-large", num_layers=17)` → the fast config.
3. Reference pairs: identical pair → BERTScore F1 = 1.0; disjoint pair → F1 = 0.0 (deterministic stub scorer; the live check belongs to E4's script).
4. ROUGE hand values: candidate "the cat sat on the mat" vs reference "the cat sat on mat" → rouge-1 F1 = 10/11, rouge-2 F1 = 2/3, rouge-l F1 = 10/11 (unigram overlap 5, candidate length 6, reference 5; bigram overlap 3 of 5/4; LCS length 5).
5. Auto-detection: 35% Cyrillic → ru; 20% → en; exactly 30% → ru (the ≥ threshold).
6. Config hash: layer 20 vs 18 → different hashes; a second run with the same config reads the cache (0 stub calls); a changed config → one new call and a separate cache entry per config.
7. Length mismatch: 3 candidates vs 2 references → `ValueError`.
8. Bad language: `lang="de"` → `InvalidConfigError`.
9. Multi-reference: scalar candidate vs 3 references → mean of 3 scores.
10. Missing extra: `find_spec("bert_score")` stubbed to `None` → `ImportError` mentioning `itersum[eval]`.
11. `per_pair=True` → lists aligned with the pairs.

## Acceptance (PLAN E2)

Reference pairs checked. Model, layer and rescaling configuration hash included in reports and cache keys. Changing layers invalidates scores.
