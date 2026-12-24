# F1: отчёт по дистилляции скореров

[English](F1-distillation.md) · строка F1 плана · Спецификация: `specifications/F1-distillation_ru.md`

Статус (25.12.2026): первые модули обучения высажены (`scorers/train/`:
`split.py`, `label.py`, `corpora.py`); сборка корпусов, проверка доли
позитивных и разметка — следующие операционные шаги.

## 1. Доказательная цепочка лицензии RuCoLA (ворота RU-грамматики, F1-D1)

Проверено 24.12.2026, перепроверено 25.12.2026. Учитель RU-грамматики —
`s-nlp/ruRoberta-large-RuCoLa-v1`.

- Репозиторий проекта RuCoLA `github.com/RussianNLP/RuCoLA` содержит LICENSE
  **Apache-2.0**; README прямо говорит: «Our baseline code and acceptability
  labels are available under the Apache 2.0 license. The copyright (where
  applicable) of texts from the linguistic publications and resources remains
  with the original authors or publishers».
- Карточка чекпоинта на HF (`s-nlp/ruRoberta-large-RuCoLa-v1`) не объявляет
  поле лицензии — фиксируется как пробел метаданных, не блокер: модель —
  файнтюн `sberbank-ai/ruRoberta-large` (Apache-2.0) на метках RuCoLA
  (Apache-2.0), опубликованный тем же проектом.
- Дистилляция никогда не перераспространяет предложения RuCoLA: в обучающие
  метки попадают только выходы учителя на наших корпусах, поэтому пункт о
  сторонних авторских правах на тексты не задействуется.
- Если авторы позже объявят иную лицензию чекпоинта, ворота
  пересматриваются.

Сборка `grammar_ru` читает этот раздел как маркер снятия блокировки
(параметр `license_marker` в `score_teacher`) — по образцу `--allow-mimic` в
`run_med_eval.py`.

## 2. Состав учителей (F1-D1)

| модель | учитель | позитивный класс |
|---|---|---|
| grammar_en | `agentlans/snowflake-arctic-xs-grammar-classifier` (MIT) | `grammatical` (точное совпадение с `id2label`) |
| grammar_ru | `s-nlp/ruRoberta-large-RuCoLa-v1` (§1) | `acceptable` (точное совпадение с `id2label`) |
| readability_en | `agentlans/deberta-v3-base-readability-v2` (Apache-2.0) | `P = (20 − s) / 19` |
| readability_ru | прокси D3 (средняя длина предложения, доля длинных слов, лексическое разнообразие) | прокси-скор через монотонную калибровку |

## 3. Корпуса (плановые объёмы)

≥ 200 тыс. предложений на модель, смесь: предложения дампов Википедии,
LLM-саммари (включая слабые модели), синтетические искажения хвостов.
RU-источники: `~/datasets/cyclic_rlhf/summary.jsonl` (статьи Википедии) и
`summary_with_responses_part.jsonl` (135 тыс. записей,
`bond005/meno-lite-0.2` на `d2ae961`). EN-источники: стриминг предложений
`wikimedia/wikipedia` тем же конвейером. Доля позитивных каждого учителя
проверяется на выборке 5 000 предложений до полной разметки (окно 20–80%).

## 4. Журнал прогресса

- 24.12.2026: закоммичены детерминированные сплиты и бернуллиевская
  разметка; проверена инвентаризация корпусов.
- 25.12.2026: высажены `corpora.py` (записи предложений с провенансом, сборка
  корпуса, выборка для проверки доли) и `score_teacher` (учителя грамматики /
  читабельности, ворота лицензии RU-грамматики) с оффлайн-тестами.
- 25.12.2026: проверки доли позитивных на выборках 5 000 предложений
  (`scripts/f1_share_check.py`, seed 42, стриминг RU-корпусов разработчика):
  **grammar_ru 0.760, readability_ru 0.647** — обе в окне 20–80% (записано в
  `reports/f1-shares/`). EN-проверки ждут EN-корпус (стриминг
  `wikimedia/wikipedia`) и освобождения эндпоинтов.
