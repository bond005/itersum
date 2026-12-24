# Этап E: прогресс оценочного контура (2026-12-24)

Кодовая часть строк E1–E9 плана реализована и протестирована; прогоны данных
остаются операционными шагами (см. «Осталось» ниже).

## Реализовано и протестировано

| Строка | Модуль / скрипт | Оффлайн-тесты |
|---|---|---|
| E1 | `evaluation/paired.py` (+ `TokenCounter.truncate` в `infra/tokens.py`), `scripts/run_paired.py` | усечение префикса и границы, одинаковые лимиты, строки ошибок по ID, страж эталона, дельты, детерминизм |
| E2 | `evaluation/metrics.py`: `compute_metrics`, `BertsConfig`, `berts_config_hash`, дисковый кэш, `preprocess_for_rouge` | маршрутизация по таблице 9, ручные значения ROUGE (10/11, 2/3, 10/11 на реальном rouge-score), инвалидация по хешу, несколько эталонов, ошибки |
| E3 | `evaluation/windows.py` + маршрутизация в `compute_metrics` | ручная проверка агрегации 511/1200 токенов, покрытие хвоста, интервальное выравнивание, пустые стороны |
| E4 | `evaluation/baselines.py`, `scripts/generate_ru_baseline.py`, `scripts/test_bertscore_ru.py` | round-trip JSON бейзлайна, детерминизм seed, порядок контрольных пар, хеш файла |
| E5 | `evaluation/lm_eval_backend.py` (`ItersumLM`), include-пак `evaluation/tasks/`, `scripts/run_lm_eval.py` | жадные переопределения, усечение по `until`, страж импорта, контракт include-пака, постпроцессинг `ours.*`; **интеграционный тест с настоящим harness** (маркер `model`): `max_gen_toks` и `until` проверены через `simple_evaluate` |
| E6 | `evaluation/ladder.py`, `scripts/run_en_ladder.py` | таблица распределения (50/20/15/15/50 + ультра-тир целиком), валидация фиксации ревизий |
| E7 | `evaluation/ru_corpus.py`, `scripts/run_ru_eval.py` | валидация манифеста (ID, разметка, происхождение, диапазон токенов), самотест непустых совпадений ROUGE (F1 = 1.0 на реальном rouge-score) |
| E8 | `evaluation/medical.py`, `scripts/run_med_eval.py` | состояния ворот прав, исключение mimic, извлечение F1-RadGraph |
| E9 | `evaluation/report.py`, `scripts/make_reports.py`; дополнение движка: `UsageStats.rejected_candidates` / `accepted_candidates` (+ `CandidateResult.accepted`, поля `LevelUsage`) | полная матрица pass/fail, включая границу ровно 5%, BLOCKED, NOT-RUN |

## Проверенные ловушки

- Штатный токенизатор rouge-score режет всё вне `[a-z0-9]`, включая кириллицу:
  идентичные кириллические пары дают F1 = 0.0. RU-скорер использует
  юникод-сохраняющий токенизатор без стемминга Портера (зафиксировано в
  спецификациях E2/E7 и в плане).
- Локальное conda-окружение (`env_for_vllm`, Python 3.10) содержит реальный
  checkout lm-evaluation-harness (0.4.14.dev0) и rouge-score: интеграционный
  тест с настоящим harness и проверки реального ROUGE выполняются там.
  Штатный набор проекта гоняется в `.venv` (Python 3.12, порог ≥ 3.11
  соблюдён).

## Ворота качества

- `.venv`: 336 passed, 3 skipped, 3 deselected; ruff и строгий mypy чисты.
- Покрытие: `core/`+`scoring/` 98% строк (порог 85%); `evaluation/` 95%.

## Осталось (операционные шаги, не код)

1. E4: сгенерировать RU rescale-бейзлайн (корпуса предложений Gazeta и
   русской Википедии, 200 тыс. пар) и прогнать `scripts/test_bertscore_ru.py`
   (слои 20/23).
2. E6: скачать датасеты лестницы, зафиксировать ревизии в
   `data/ladder_config.json`, прогнать лестницу на реальном LLM-endpoint.
3. E7: заморозить выборку Gazeta (50 статей ≥ 8 тыс. токенов), собрать 20
   юридических документов с происхождением, провести протокол
   «два аннотатора + арбитр».
4. E8: сверить DUA PhysioNet и условия зеркала MIMIC; прогнать трек или
   пометить его BLOCKED.
5. E9: подать измеренные числа в `scripts/make_reports.py` и выпустить
   `reports/E9-thresholds.md`.
