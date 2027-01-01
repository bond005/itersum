# H10. Реестр D4a: кандидаты из MTRAG (операционный прогон)

[English](H10-register.md) · [Данные D2–D4](../specifications/H10-corpus_ru.md) · [Контракт вехи живых провайдеров](../specifications/H10-d6a-live_ru.md) · [Отчёт вехи](H10-d6a-live_ru.md)

**01.01.2027, рабочая машина руководителя.** Строки-кандидаты трека A построены из IBM MTRAG на закреплённой ревизии `e0970de1b1207c2a9506adf238e6e1a22037e38a` командой `scripts/h10_register.py mtrag`.

## Входы и происхождение

- Источник: `mtrag-human/generation_tasks/reference.jsonl` на закреплённой ревизии, 842 строки (709 `ANSWERABLE`, 68 `PARTIAL`, 55 `UNANSWERABLE`, 10 `CONVERSATIONAL`), SHA-256 `b3dde407…` (сохранён как `runs/H10/data/mtrag-reference.jsonl`, вне отслеживаемых файлов).
- Исключение H9: целые диалоги из `data/h9-dataset/bertscore-text-pairs/mtrag_tasks.csv` (141 реплика) — убрано 358 строк MTRAG (H10-corpus D4a).
- Допустимость: `ANSWERABLE`, ровно один эталон, непустые свидетельства, instruction из последней реплики диалога; 101 строка не прошла эти фильтры.

## Выход

- `runs/H10/data/register.jsonl`: **383 строки-кандидата**, по файлу-выгрузке на каждую в `runs/H10/data/mtrag-extracted/`.
- Все права `use_ok=false`, `send_ok=false`, `redistribute_ok=false` (по умолчанию запрещено; руководитель утверждает права после проверки прав по каждому отрывку).
- Проверка: настоящий этап `sources` читает все 383 строки — `rows_in=383, rows_ok=0, rows_excluded=383` с причиной `use not permitted`, как и положено до утверждения.

## Утверждение

**01.01.2027, решение руководителя:** MTRAG — публичный датасет под Apache-2.0; все 383 строки разрешены к использованию, внешней передаче и публикации. Редакция реестра `runs/H10/data/register-pilot-r1.jsonl` выставляет `use_ok=true`, `send_ok=true`, `redistribute_ok=true` (рецензент `lead`), SHA-256 `2897b035bb6f17d0e8f748d20edc752600ffb4cb2bc46e64d0d0913d3ec3f4e2`. Пилотный этап `sources` читает все 383 строки: `rows_in=383, rows_ok=383`; `split` строит 379 групп, все в сплите `pilot`.

## Ожидает

Реестр B/C (дампы Викимедиа RU/EN, связи Wikidata) и заказанные экспертные задания ещё предстоит курировать.
