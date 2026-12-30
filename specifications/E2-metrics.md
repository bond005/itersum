# E2. Offline metrics

[Русский](E2-metrics_ru.md) · [Plan](PLAN.md)

**Implemented.** `evaluation/metrics.py` computes and caches scores. Verify configuration hashes across [E1](E1-paired.md) and [E5](E5-lm-eval.md) reports.

## E2-D1. API

`compute_metrics(candidates, references, lang, metrics=("rouge-1", "rouge-2", "rouge-l", "bertscore"), *, berts_config=None, per_pair=False, cache_dir=None, windowed=True)`

Pair equal-length sequences by index; a scalar candidate with multiple references is scored against each. Return metric means or aligned lists (`per_pair=True`). Unequal sequence lengths → `ValueError`; invalid metric or language → `InvalidConfigError`; no metrics → `{}`. Languages: `ru`, `en`, `auto` (first candidate, ≥30% Cyrillic among letters → RU). Use explicit languages for evaluation. Imports stay lazy and outside runtime; missing dependencies raise `ImportError` naming `itersum[eval]`.

## E2-D2, E2-D3. ROUGE

Report `rouge_score` F1 for 1/2/L. `preprocess_for_rouge` leaves EN unchanged (Porter in scorer); RU lowercases, retains Unicode letters and digits, normalizes whitespace and uses Russian Snowball on both sides. Keep native task metrics separate. BERTScore receives original text.

## E2-D4, E2-D6, E2-D7. BERTScore

RU: `ai-forever/ru-en-RoSBERTa` L20; EN: `FacebookAI/roberta-large-mnli` L19. Optional fast EN: `roberta-large` L17. `BertsConfig` defaults to raw F1; [E3](E3-windows.md) handles long pairs, [E4](E4-ru-rescale.md) defines optional rescaling. Include `berts_config_hash` (SHA-256 of canonical settings: model, layer, rescaling and baseline identity) in reports and BERTScore keys. Disk keys include text pair, metric and implementation version. Cache precedence: `cache_dir`, `ITERSUM_EVAL_CACHE`, `~/.cache/itersum/eval-cache`.

## Acceptance

- `the cat sat on the mat` / `the cat sat on mat`: ROUGE-1/L = 10/11, ROUGE-2 = 2/3. `книга` / `книгой`: RU ROUGE-1 = 1.
- A stub returning 1 and 0 for two references gives 0.5 or `[1, 0]`. Repeating a pair reuses scores; changing the layer or rescaling changes the hash and forces recomputation.
