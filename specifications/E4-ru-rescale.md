# E4: RU BERTScore rescale baseline and live validation

[Русский](E4-ru-rescale_ru.md) · PLAN row E4 · Spec v1.4: §7.6 (functions 3–4), table 9

Goal: `evaluation/baselines.py` generates and applies the RU rescale baseline (the official bert_score baseline files do not contain `ai-forever/ru-en-RoSBERTa`); `scripts/test_bertscore_ru.py` validates the live RU configuration (six control pairs, layer 20 vs 23).

## Dependencies

E2 (`BertsConfig`, `bertscore_config_hash`, scorer factory); §7.6; `[eval]` extra.

## Decisions (E4-D1)

- **Baseline corpus.** 200 000 random sentence pairs, fixed seed: 100 000 pairs drawn from Gazeta (news, the same corpus family as the E7 RU track) and 100 000 from a Russian Wikipedia sample. A pair is two sentences drawn independently at random (bert_score's convention). Corpus provenance and draw script are recorded in the baseline metadata.
- **Baseline file.** `src/itersum/evaluation/data/bertscore_baseline_ru.json` (inside the package, so it ships with the wheel) with `{"mean": ..., "std": ..., "n_pairs": 200000, "seed": ..., "corpora": {...}, "config_hash": ..., "generated_at": ...}`. The file is tiny (two numbers plus metadata) and is committed; its sha256 is recorded in every report that uses rescale and enters the E2 config hash, so a changed baseline invalidates cached scores. Until the file exists, enabling RU rescale raises a clear `FileNotFoundError` pointing at the generation script. *(The D1 claim that the JSON is loadable by bert_score via `baseline_path` was wrong — see E4-D2.)*
- **Generation.** `generate_ru_baseline(out_path, n_pairs_per_corpus=100000, seed=..., device=None)` calls the E2 scorer on the pairs and writes the JSON; the runner is `scripts/generate_ru_baseline.py`. The script requires the model and the corpora (marked `model`; not part of the default suite).
- **Rescale application, both languages uniformly.** `BertsConfig.rescale_with_baseline=True` resolves `baseline_path` per language: ru → the bundled `data/bertscore_baseline_ru.json`; en → the official bert_score baseline for the configured model (via `bert_score.get_rescale_baseline`, `lang="en"`), raising a clear error if none exists. An explicit `baseline_path` overrides both. The option is applied identically to both languages — no language gets special-cased scoring.
- **Live validation script.** `scripts/test_bertscore_ru.py` runs the *real* model once: six fixed RU control pairs (2 identical, 2 paraphrases, 2 unrelated), asserts mean(identical) > mean(paraphrase) > mean(unrelated), computes the same ordering for layers 20 and 23, prints both orderings, the config hash and the baseline file hash. It is the acceptance step of §7.6 ("validated at first successful model load").

## Testable examples (offline)

1. Stub scorer + scripted pair sentences: `generate_ru_baseline` writes a JSON whose `mean`/`std` match the scripted scores, `n_pairs` equals the count, and metadata (seed, corpora, config hash) round-trips.
2. Baseline file hash: two baselines with different content → different sha256 → different E2 config hashes.
3. Rescale resolution: `rescale_with_baseline=True`, lang="ru" without explicit path → the resolved path points at the bundled file; lang="en" → the official path lookup is invoked for the configured model; explicit `baseline_path` wins.
4. Control-pair ordering: the ordering check function accepts `identical > paraphrase > unrelated` and rejects a permuted order (unit-tested without models).
5. Layer comparison: the comparison routine reports both layers' orderings and flags agreement/disagreement (stub scores).

## Acceptance (PLAN E4)

Save the baseline file hash and the six control pair results. Check ordering: identical > paraphrase > unrelated. Compare L20 and L23 in `scripts/test_bertscore_ru.py`.

## Decision (E4-D2): rescale application fixed (2026-12-25)

- **Verified defect.** Passing the bundled JSON baseline to
  `BERTScorer(baseline_path=...)` crashes: bert_score reads `baseline_path`
  with `pd.read_csv(...).iloc[num_layers]`, the JSON yields an 11×1 frame and
  `.iloc[19]` raises `IndexError` (reproduced on the real RU scorer). The
  E4-D1 claim that the JSON is "compatible with the format bert_score loads"
  was wrong; the live validation never exercised the rescale path (it scores
  raw), so the defect stayed latent. The E2 wiring (`_resolved_baseline_path`)
  fed the JSON into a path that can only consume bert_score's tsv tables.
- **Fix.** `_get_bert_scorer` always constructs the scorer with
  `rescale_with_baseline=False` (no `baseline_path` argument). The rescale is
  applied by the caller (`_bertscore_values`) uniformly to the short and the
  chunked path: **en** → the official per-metric baseline of the configured
  model (the scorer's `baseline_vals` property, F1 column); **ru** → the
  bundled baseline mean applied to F1 as `(f1 − mean) / (1 − mean)`. The E2
  config hash still carries the flag and the baseline-file sha256, so cache
  keys stay correct.
- **Impact.** No existing numbers change: every data run so far used
  `rescale_with_baseline=False`.

## Testable examples (E4-D2, offline)

1. Scorer factory: the constructed scorer never receives `baseline_path` or
   `rescale_with_baseline` arguments (asserted through a stub `BERTScorer`).
2. Rescale application: `rescale_with_baseline=True, lang="ru"` rescales a
   stub-scored F1 with `(f1 − mean) / (1 − mean)` using the bundled mean;
   `lang="en"` uses the scorer's baseline F1 value (stub `baseline_vals`).
3. `model`-marked: the real RU scorer with rescale enabled maps the identical
   control pair to 1.0 and reduces a paraphrase pair below its raw value.
