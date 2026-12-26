# B2: Инварианта бюджета I1, подсчёт токенов, промпты

[English](B2-budget.md) · строка B2 плана · Спецификация v1.4: шаг 1 раздела 5.2, I1 раздела 7.2, раздел 7.5

Цель: считать токены модели в `infra/tokens.py` по лестнице A2 D3; дать шаблоны RU/EN в `prompts/` с пользовательскими переопределениями; вычислять `usable`; проверять полностью отрисованный промпт и резерв на ответ перед каждой отправкой. Равенство `prompt_tokens + max_completion_tokens == max_input_tokens` допустимо; превышение на один токен даёт `BudgetViolationError` без единой отправки.

## Зависимости

- A2: D1 (граница usable, представительные подстановки), D3 (лестница токенизаторов).
- B1: `TokenizerConfig`, `SummarizerConfig`, исключения, поле `extra_prompts`.
- В валидацию B1 добавляется одна реализуемая здесь проверка: `extra_prompts` содержит только известные виды шаблонов и корректно форматируется.

## Контракты модулей

| Модуль | Содержание |
|---|---|
| `infra/tokens.py` | `TokenCounter` (лестница D3), `compute_usable()`, `ensure_budget()` |
| `prompts/__init__.py` | `DEFAULT_TEMPLATES`, `render_prompt()`, `validate_extra_prompts()`, `REPRESENTATIVE_PARAMS` |

## TokenCounter

Создаётся один раз на прогон: `TokenCounter(backend, tokenizer_name, model_name)`. Токенизатор определяется лениво при первом вызове `count()`.

- `count(text: str) -> int` — детерминированное целое.
- `fallback_warning: str | None` — заполняется только при использовании ступени 3. Движок (C2) переносит текст в `SummaryResult.warnings`.
- `load_encoding(name)` — встроенная кодировка tiktoken (офлайн).

Лестница выбора (A2 D3):

1. `backend = "auto"`: если `transformers` импортируется и `tokenizer.name` похож на репозиторий Hugging Face (содержит `/`), выполняется попытка `AutoTokenizer.from_pretrained(name)`; при `OSError` / `ValueError` / `ImportError` происходит тихий переход на ступени 2–3.
2. Известные проприетарные или OpenAI-совместимые модели → `tiktoken` со статической таблицей:

| Кодировка | Префиксы моделей |
|---|---|
| `o200k_base` | `gpt-4o`, `gpt-4.1`, `chatgpt-4o`, `o1`, `o3`, `o4`, `gpt-5` |
| `cl100k_base` | `gpt-4`, `gpt-4-turbo`, `gpt-3.5-turbo`, `text-embedding-3` |

3. Всё остальное → `tiktoken` с `cl100k_base`; `fallback_warning` содержит имя модели и запасную кодировку.

`backend = "tiktoken"` пропускает ступень 1. `backend = "hf"` / `"local"` принудительно выбирают ступень 1 и дают `InvalidConfigError`, если `transformers` не импортируется или модель не загружается.

Обе кодировки входят в состав пакета (`itersum/data/*.tiktoken`, из openai/tiktoken, MIT; sha256 зафиксированы в `NOTICE.md`): подсчёт полностью офлайн, `tiktoken.get_encoding` не вызывается (проверено регрессионным тестом), счётчики совпадают с апстримом (якорные значения закреплены в тестах).

## Арифметика бюджета

```python
def compute_usable(max_input_tokens, max_completion_tokens, system_tokens, template_tokens) -> int
def ensure_budget(prompt_tokens: int, max_input_tokens: int, max_completion_tokens: int) -> None
```

- `compute_usable` — чистая арифметика: `max_input − max_completion − system − template`. Валидация конфигурации (B1) отклоняет `usable < 512` (A2 D1).
- `ensure_budget` — последний рубеж на каждом пути запроса, включая принудительные финальные свёртки: `prompt_tokens + max_completion_tokens ≤ max_input_tokens`, равенство допустимо, нарушение → `BudgetViolationError`, в сообщении три числа. Нарушение считается ошибкой программирования; ничего не отправляется.

## Промпты

Виды шаблонов: `"system"`, `"leaf"`, `"final"`. Подстановки: `{text}` (полезная нагрузка), `{part}`, `{total}`, `{position}` (локализованное слово), `{criteria}` (пользовательские дополнительные критерии, B2-D3). Черновики по умолчанию для 0.1.0 (формулировки настраиваются в G1; тесты проверяют структуру, не формулировки):

- system EN: *«You are a professional summarizer. Produce concise, faithful summaries that keep all key facts, named entities and numbers.»*
- leaf EN: *«Summarize part {part} of {total} of a long document ({position} of the document). Keep key facts, named entities and numbers; drop redundant detail.{criteria}\n\n{text}»*
- final EN: *«Synthesize the following intermediate summaries of one document into a single coherent summary. Merge and restructure their content; do not list the parts.{criteria}\n\n{text}»*
- Русские версии с теми же подстановками; слова позиции: «начало» / «середина» / «конец» (EN: `beginning` / `middle` / `end`).

`REPRESENTATIVE_PARAMS = {"part": "1", "total": "1", "position": начало, "text": "", "criteria": ""}` — используется для вычисления `usable` при валидации (A2 D1). Проверка перед запросом использует фактическую отрисовку; C1 гарантирует, что чанк помещается до отправки, поэтому на корректных путях `ensure_budget` не срабатывает.

`render_prompt(kind, lang, **params) -> str` — чистая функция. `validate_extra_prompts(extra: dict[str, str]) -> None` — даёт `InvalidConfigError` при неизвестных видах или шаблонах, не форматирующихся с `REPRESENTATIVE_PARAMS`; вызывается из валидации B1.

Шаблоны не несут встроенного счётчика слов: длину аннотации ограничивает
только технический кап `max_completion_tokens`. `criteria` (поле
`SummarizerConfig`, по умолчанию `""`) рендерится в `{criteria}`: непустое
значение вставляет блок `"\nCriteria: …"` / `"\nКритерии: …"`, пустое не
добавляет ничего. Любое пользовательское ограничение (длина, стиль,
аспекты, вопросы) идёт через `criteria` или `extra_prompts` — библиотека
сама никогда не смешивает семантические запросы с токенным бюджетом.
Решения B2-D2/B2-D3 отменяют черновую производную.

## Ошибки

- `BudgetViolationError` — нарушена инварианта I1, ноль отправок, в сообщении числа токенов промпта, ответа и входа.
- `InvalidConfigError` — `hf`/`local` без `transformers`; некорректный `extra_prompts`.
- Запас ступени 3 — предупреждение, не ошибка (A2 D3).

## Проверяемые примеры

1. `count` с внедрённым токенизатором по пробелам: `"Hello world"` → 2.
2. Ступень 2 лестницы офлайн: импорт `transformers` заглушён, модель `gpt-4.1-mini` → `o200k_base`; счёт равен `len(tiktoken.get_encoding("o200k_base").encode(text))`.
3. Модель `gpt-3.5-turbo` → `cl100k_base`.
4. Модель `mystery-llm` → `cl100k_base` и установлен `fallback_warning`, в сообщении есть имя модели.
5. `backend="tiktoken"`, модель `bert-base-uncased` → ступень 3 (без попытки HF, с предупреждением).
6. `backend="hf"` с заглушённым импортом `transformers` → `InvalidConfigError`.
7. `ensure_budget`: `max_input=1024`, `max_completion=512`, промпт 512 → допустимо (равенство); промпт 513 → `BudgetViolationError`, в сообщении `513`, `512`, `1024`.
8. `compute_usable(2048, 512, 100, 200)` → 1236.
9. `render_prompt("leaf", "en", part=2, total=10, position="middle", text="X")` содержит `2`, `10`, `middle`, `X`; `criteria="Focus on dates."` добавляет `Criteria: Focus on dates.`; русская версия содержит русское слово позиции и префикс `Критерии:`.
10. `extra_prompts={"leaf": "Custom {text} {part}"}` переопределяет шаблон; неизвестный вид `"zzz"` → `InvalidConfigError`; шаблон с неизвестной подстановкой → `InvalidConfigError`.
11. `count` детерминирован: два вызова дают равные результаты.

## Приёмка (строка B2 плана)

`prompt_tokens + max_completion_tokens = max_input_tokens` допустимо. Превышение на один токен даёт `BudgetViolationError` с нулём отправок.

## Решение (B2-D3): без встроенного счётчика слов; пользовательские критерии расширяют промпты (26.12.2026)

- **Ошибка.** Черновик вычислял запрошенный объём аннотации из размера
  входа: `target_words = max(30, int(payload_tokens * 0.75))` — примерно
  число слов самого входа, инструкция «перепиши той же длины», а не
  суммаризация; технический кап затем молча резал вывод (малые капы) или
  позволял модели заполнять абсурдные объёмы (большие). Счётчик слов внутри
  библиотеки смешивает семантический параметр задачи с техническими
  лимитами инференса. `itersum` существует ради преодоления **технических**
  ограничений; семантические ограничения длины, если они вообще нужны, —
  выбор пользователя, а не библиотеки.
- **Исправление.** (1) Дефолтные шаблоны не содержат инструкции о числе
  слов; длину ограничивают только технический стоп `max_completion_tokens`
  и ворота сжатия. (2) `criteria` (поле конфига, по умолчанию `""`, не более
  10 000 символов) рендерится в плейсхолдер `{criteria}` всех видов
  шаблонов: непустые значения вставляют локализованный блок
  `"Criteria: …"` / `"Критерии: …"`, пустые не добавляют ничего.
  (3) `extra_prompts` по-прежнему переопределяет шаблоны целиком, а
  `{question}` (E10-D1) несёт пользовательские вопросы. `target_words` и
  `WORDS_PER_TOKEN` удалены из движка полностью.
