# B5: Одношаговый режим версии 0.1.0 и первый пример

[English](B5-example.md) · строка B5 плана · Спецификация v1.4: шаг 2 и шаг 3a раздела 5.2, раздел 7.3

Цель: выпустить минимальный рабочий движок: короткий документ суммаризуется за один проход через оба API при `n_candidates = n_candidates_final = 1`. Фиксированные ответы RU/EN дают одинаковые текст и usage. Модели оценки и скоринга не загружаются.

## Зависимости

- B1 (конфигурация, `SummaryResult`, фасад), B2 (счётчик, промпты, `ensure_budget`), B3 (клиент), B4 (кэш, `UsageStats.add_completion`).

## Контракты модулей

| Модуль | Содержание |
|---|---|
| `core/summarizer.py` | `IterativeSummarizer` — в 0.1.0 одношаговый движок; иерархия приходит в C2 |
| `itersum/api.py` | проводка фасада: `summarize` / `summarize_async` → общий движок (B1) |
| `examples/single_pass.py` | выполняемый пример: короткий документ через оба API, конечная точка из окружения |

## Поведение движка (0.1.0)

Движок на прогон:

1. создаёт `TokenCounter` (B2) и считает вход → `n`;
2. вычисляет `usable` с `REPRESENTATIVE_PARAMS` (A2 D1, B2);
3. `n > usable` → `NotImplementedError` (временно; C2 заменяет на иерархию);
4. `n_candidates > 1` или `n_candidates_final > 1` → `NotImplementedError` (временно; D1 заменяет на генерацию кандидатов и скоринг);
5. `trace=True` → `NotImplementedError` (временно; C4 заменяет на дерево саммари);
6. определяет `language` / `prompt_lang` (B1);
7. отрисовывает шаблон `final` с `part=1, total=1, position=начало`, `question = question or config.question` в system (B2-D3);
8. вызывает `ensure_budget(...)` до отправки (B2);
9. вызывает `complete()` один раз с `temperature = sampling_temperatures[0]`;
10. собирает `SummaryResult`: `text` из ответа, `tree=None`, `usage` через `UsageStats.add_completion`, `candidate_scores={}`, `warnings` = предупреждение счётчика о запасном токенизаторе + предупреждения кэша (B2, B4).

Пустые ответы в 0.1.0 пропускаются как есть (выбраковка приходит в D1); ограничение задокументировано. Заменено в C3: вход сверх `usable` теперь выполняет цикл иерархии, а не даёт `NotImplementedError`.

## Скрипт-пример

`examples/single_pass.py`: читает `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `OPENAI_MODEL` из окружения; короткий английский документ; вызывает `summarize` и `summarize_async`; печатает оба саммари и usage. Только базовые зависимости.

## Проверяемые примеры

1. Поддельный транспорт возвращает фиксированный английский текст; `summarize("short text", cfg)` → `text == "fixed"`, `usage.requests == 1`.
2. Фиксированный русский текст → поведение то же.
3. `summarize` и `summarize_async` с одним поддельным клиентом → равные `text` и `usage`.
4. Вход больше `usable` (сгенерированный текст на 600 токенов, минимальная корректная конфигурация) → `NotImplementedError`.
5. `n_candidates=3` → `NotImplementedError`; `trace=True` → `NotImplementedError`.
6. После полного прогона `torch` и `transformers` отсутствуют в `sys.modules` (проверка в подпроцессе, офлайн-транспорт).
7. Скрипт-пример: поток стандартного `http.server` возвращает фиксированный ответ; `examples/single_pass.py` запускается подпроцессом с окружением, указывающим на него; код выхода 0, в stdout фиксированный текст. Офлайн (только localhost).
8. Ноль сети в наборе по умолчанию: весь тестовый набор B5 работает на поддельных транспортах.

## Приёмка (строка B5 плана)

Обработать короткий документ с `n_candidates = n_candidates_final = 1` через оба API. Фиксированные ответы RU/EN дают одинаковые текст и usage. Модели оценки и скоринга не загружаются.
