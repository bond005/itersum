# B1: Публичный API и конфигурация

[English](B1-api.md) · строка B1 плана · Спецификация v1.4: §6.3, §7.1, §7.3

Цель: определить публичную поверхность версии 0.1.0: неизменяемый `SummarizerConfig` с вложенными секциями, его валидацию и JSON-обход туда и обратно, функции-фасады `summarize` / `summarize_async`, объект результата `SummaryResult` (с `UsageStats`) и иерархию исключений. `InvalidConfigError` и `EmptyInputError` должны возникать до любого обращения к LLM.

## Зависимости

- A2: D1 (граница `usable = 512`), D3 (лестница токенизаторов). Валидация `usable` использует счётчик токенов из B2.
- B2: `infra/tokens.TokenCounter` даёт числа для валидации.
- Структура модулей: §6.3. Тесты повторяют структуру модулей в `tests/`.

## Контракты модулей

| Модуль | Содержание |
|---|---|
| `itersum/__init__.py` | Экспортирует `summarize`, `summarize_async`, `SummarizerConfig`, `SummaryResult` и четыре исключения |
| `itersum/config.py` | Неизменяемые dataclass-классы `SummarizerConfig`, `ClientConfig`, `TokenizerConfig`, `ScoringConfig`; валидация; `to_json` / `from_json` |
| `itersum/exceptions.py` | `BudgetViolationError`, `InvalidConfigError`, `EmptyInputError`, `AllCandidatesRejectedError` |
| `itersum/api.py` | Тонкий фасад. Обе точки входа вызывают один общий асинхронный движок (`core/summarizer.py`). Синхронная версия доводит сопрограмму до конца на новом цикле событий и даёт ошибку, если вызвана из работающего цикла |
| `itersum/result.py` | `SummaryResult`, `UsageStats` (неизменяемые dataclass-классы) |

## Конфигурация

`SummarizerConfig` — неизменяемый dataclass-класс с вложенными неизменяемыми секциями. Поля, значения по умолчанию и ограничения соответствуют таблице 6 раздела 7.1 с поправками A2:

| Поле | Тип | По умолчанию | Ограничение |
|---|---|---|---|
| `max_input_tokens` | int | обязательное | ≥ 1024 |
| `max_completion_tokens` | int | 512 | 64–8192; чисто технический стоп — никогда не переписывает инструкцию |
| `question` | str | `""` | пользовательское дополнение, попадающее в системный промпт после инструкции, отделённое двумя переводами строки (E10-D1, B2-D3) |
| `overlap_ratio` | float | 0.1 | 0.0–0.25 |
| `max_depth` | int | 8 | 1–32 |
| `n_candidates` | int | 3 | 1–8; 1 отключает скоринг |
| `n_candidates_final` | int | 5 | 1–8 |
| `sampling_temperatures` | tuple[float, …] | (0.3, 0.7, 1.0) | непустой; короче `n_candidates` → циклическое повторение |
| `language` | `"ru"` / `"en"` / `"auto"` | `"auto"` | auto: ≥ 30% кириллических символов → `"ru"` |
| `grammar_model_en` | str | `agentlans/snowflake-arctic-xs-grammar-classifier` | непустой |
| `grammar_model_ru` | str | `s-nlp/ruRoberta-large-RuCoLa-v1` | не должен начинаться с `agentlans/` (A.4) |
| `readability_model_en` | str | `agentlans/deberta-v3-base-readability-v2` | непустой |
| `weights` | tuple[float, float] | (0.5, 0.5) | грамматичность, читабельность; сумма = 1.0 |
| `min_compression_ratio` | float | 0.95 | (0.0, 1.0] |
| `prompt_lang` | `"ru"` / `"en"` | = `language` | при `language = "auto"` определяется по языку текста в момент вызова |
| `scoring.backend` | `"auto"` / `"hf"` / `"spacy"` | `"auto"` | auto: `hf` при установленном extra `[scoring]`, иначе `spacy` |
| `scoring.spacy_package` | str | `itersum_scorers` | суффикс пакета по языку (`-ru` / `-en`) |
| `client.base_url` | str | из env `OPENAI_BASE_URL` | OpenAI-совместимая конечная точка |
| `client.api_key` | str / None | из env `OPENAI_API_KEY` | не сериализуется, не попадает в журналы |
| `client.model` | str | обязательное для вызовов LLM | одновременно значение `tokenizer.name` по умолчанию; в таблице 6 отсутствует, добавлено как уточнение |
| `client.rate_min_delay` | float | 2.0 | секунды между стартами запросов |
| `client.rate_max_simultaneous` | int | 10 | ≥ 1 |
| `client.rate_max_per_minute` | int | 100 | ≥ 1 |
| `client.retry_times_sec` | tuple[float, …] | (2, 2, 2, 2, 2) | паузы между повторными попытками |
| `client.cache_dir` | str / None | None | каталог дискового кэша; None отключает кэш |
| `client.reasoning_effort` | str / None | None | усилие рассуждений для моделей с принудительным thinking (low/high/max); None — не передаётся |
| `tokenizer.backend` | `"auto"` / `"tiktoken"` / `"hf"` / `"local"` | `"auto"` | лестница по A2 D3 |
| `tokenizer.name` | str / None | None | по умолчанию: `client.model` |
| `trace` | bool | False | заполнять `SummaryResult.tree` |
| `extra_prompts` | dict[str, str] | {} | пользовательские переопределения шаблонов (B2) |

## Валидация

Все проверки выполняются при создании объекта и дают `InvalidConfigError` с названием поля в сообщении. Порядок проверок фиксирован: ошибки типов; выход за диапазоны из таблицы; пустой `sampling_temperatures`; сумма `weights` ≠ 1.0; `grammar_model_ru`, начинающийся с `agentlans/`; `tokenizer.backend` `hf`/`local` без импортируемого `transformers`; `usable < 512` (A2 D1). Сообщается первое нарушенное ограничение.

## JSON-обход туда и обратно

`to_json()` возвращает плоский словарь с ключами через точку (`"client.base_url"`, `"tokenizer.backend"`, …); `from_json(dict)` восстанавливает конфигурацию. `client.api_key` исключён из `to_json`, из `repr` и из журналов; при `from_json` он читается из переменных окружения заново. Равенство после обхода выполняется для всех полей, кроме `client.api_key` (секрет).

## API и результат

```python
def summarize(text: str, config: SummarizerConfig) -> SummaryResult: ...
async def summarize_async(text: str, config: SummarizerConfig) -> SummaryResult: ...
```

Обе функции дают `EmptyInputError` для `None`, нестрокового или пустого (после отсечения пробелов) текста до обращения к клиенту.

`SummaryResult` (неизменяемый): `text` (str); `tree` (SummaryTree / None, `None` при `trace=False`; тип определяется здесь, заполнение приходит в C4); `usage` (`UsageStats`: `requests`, `input_tokens`, `output_tokens`, `cache_hits`, `per_level`); `candidate_scores` (словарь «уровень → идентификатор чанка → список кортежей (temperature, grammar, readability, composite)»; пуст в 0.1.0); `warnings` (list[str]).

## Проверяемые примеры

1. `max_input_tokens=1023` → `InvalidConfigError` (в сообщении есть `max_input_tokens`).
2. `max_input_tokens=1024`, `max_completion_tokens=4096`, шаблоны по умолчанию → `usable` < 512 → `InvalidConfigError` (в сообщении есть `usable`).
3. Исходы A2 D1: поддельный токенизатор даёт `usable` 511 / 512 / 513 → ошибка / допустимо / допустимо.
4. `weights=(0.6, 0.5)` → `InvalidConfigError`; `(0.5, 0.5)` → допустимо.
5. `overlap_ratio=0.25` → допустимо; `0.26` → `InvalidConfigError`.
6. `n_candidates=0` → `InvalidConfigError`; `8` → допустимо.
7. `sampling_temperatures=()` → `InvalidConfigError`; `(0.2,)` при `n_candidates=3` → циклически до `[0.2, 0.2, 0.2]` (вспомогательная функция `temperatures_for(n)`).
8. `grammar_model_ru="agentlans/anything"` → `InvalidConfigError`.
9. `language="auto"`: текст ровно с 30% кириллических символов → `"ru"`; 29% → `"en"`.
10. Обход: `cfg → to_json → from_json → cfg2`, `cfg2 == cfg`; в JSON-словаре нет ключа `api_key`; в `repr(cfg)` нет секрета.
11. `summarize("   \n", cfg)` → `EmptyInputError`; поддельный клиент зафиксировал ноль отправок.
12. Некорректная конфигурация → `InvalidConfigError` при создании, ноль отправок.
13. `trace=False` → `result.tree is None`.
14. `summarize` и `summarize_async` с одним поддельным клиентом возвращают одинаковые `text` и `usage` (общий движок, приёмка B5).

## Приёмка (строка B1 плана)

Конфигурация проходит JSON-обход без учётных данных. `InvalidConfigError` и `EmptyInputError` возникают до обращения к LLM. Обе языковые версии документа совпадают.
