# E4: RU BERTScore rescale baseline and live validation

[Русский](E4-ru-rescale_ru.md) · PLAN row E4 · Spec v1.4: §7.6 (functions 3–4), table 9

Goal: `evaluation/baselines.py` generates and applies the RU rescale baseline (the official bert_score baseline files do not contain `ai-forever/ru-en-RoSBERTa`); `scripts/test_bertscore_ru.py` validates the live RU configuration (six control pairs, layer 20 vs 23).

## Dependencies

E2 (`BertsConfig`, `bertscore_config_hash`, scorer factory); §7.6; `[eval]` extra.

## Decisions (E4-D1)

- **Baseline corpus.** 200 000 random sentence pairs, fixed seed: 100 000 pairs drawn from Gazeta (news, the same corpus family as the E7 RU track) and 100 000 from a Russian Wikipedia sample. A pair is two sentences drawn independently at random (bert_score's convention). Corpus provenance and draw script are recorded in the baseline metadata.
- **Baseline file.** `src/itersum/evaluation/data/bertscore_baseline_ru.json` (inside the package, so it ships with the wheel) with `{"mean": ..., "std": ..., "n_pairs": 200000, "seed": ..., "corpora": {...}, "config_hash": ..., "generated_at": ...}` — compatible with the format `bert_score` loads via `baseline_path`. The file is tiny (two numbers plus metadata) and is committed; its sha256 is recorded in every report that uses rescale and enters the E2 config hash, so a changed baseline invalidates cached scores. Until the file exists, enabling RU rescale raises a clear `FileNotFoundError` pointing at the generation script.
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
