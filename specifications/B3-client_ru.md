# B3: Асинхронный клиент OpenAI с ограничением частоты и повторными попытками

[English](B3-client.md) · строка B3 плана · Спецификация v1.4: §2.3, §7.1 `client.*`, надёжность в разделе 8

Цель: построить `CachedAsyncOpenAI` в `infra/client.py` по образцу RAGU: `OPENAI_BASE_URL` / `OPENAI_API_KEY`, ограничения частоты и одновременности, повторные попытки для сетевых ошибок, 429 и 5xx с настроенными паузами. Тесты воспроизводят сценарии 429 → 200, постоянного 400 и исчерпания попыток, проверяют задержки и пиковую одновременность.

## Зависимости

- B1: `ClientConfig`, исключения.
- B4: кэш. B3 определяет протокол и точку внедрения `cache: ResponseCache | None`; `None` (по умолчанию) отключает кэш. Реализация хранилища — в B4.

## Контракт модуля

`infra/client.py`:

- `Completion` — неизменяемый dataclass-класс: `text: str`, `prompt_tokens: int`, `completion_tokens: int`, `from_cache: bool`.
- `CachedAsyncOpenAI(cfg: ClientConfig, *, sleep: Callable[..., Awaitable[None]] = asyncio.sleep, cache: ResponseCache | None = None, http_client: httpx.AsyncClient | None = None)`.
- `async complete(messages: list[dict[str, str]], *, temperature: float, max_completion_tokens: int) -> Completion`.
- `RateLimiter(min_delay, max_per_minute, max_simultaneous, window_seconds=60.0, sleep=...)` — отдельный регулятор, тестируемый с поддельными задержками и коротким окном.

## Поведение

**Создание.** `base_url` берётся из `ClientConfig` (переменная окружения `OPENAI_BASE_URL` по B1), `api_key` — из `OPENAI_API_KEY`. Отсутствующий `api_key` даёт `InvalidConfigError` с именем переменной в сообщении (локальные серверы задают фиктивное значение). Клиент оборачивает `openai.AsyncOpenAI(base_url, api_key, http_client=...)`; внедряемый `http_client` позволяет строить детерминированные офлайн-тесты на `httpx.MockTransport`. Клиент ничего не пишет в журнал; ключ API не появляется в записях журнала.

**Запрос.** `complete()` отправляет один chat completion с `model`, `messages`, `temperature` и `max_tokens = max_completion_tokens` (имя `max_tokens` — самая совместимая форма протокола; поле конфигурации сохраняет имя из спецификации `max_completion_tokens`). `usage` из ответа заполняет `prompt_tokens` / `completion_tokens`; отсутствующий `usage` считается нулём. `text` — содержимое первого варианта ответа (может быть пустым; выбраковка кандидатов — задача D1). При успехе ответ сохраняется в кэш, если кэш настроен; при выдаче из кэша `from_cache=True`.

SDK `openai` закреплён на линейке 3.x: она обслуживает HTTP через `httpx2`, и клиент внедряет `httpx2.AsyncClient` (в офлайн-тестах — `MockTransport`). Собственные повторы SDK отключены (`max_retries=0`), поэтому политика повторов ниже — единственная.

**Ограничение частоты.** Каждая сетевая попытка проходит через регулятор:

1. минутное окно: очередь моментов старта; если окно заполнено, ожидание до выхода старейшего старта;
2. минимальная задержка между стартами запросов: доспать остаток `min_delay` с момента последнего старта;
3. одновременность: `asyncio.Semaphore(max_simultaneous)`, освобождается после попытки.

Повторные попытки — это попытки: каждая проходит через регулятор.

**Повторные попытки.** Повторяются: сетевые ошибки (`httpx.TransportError`, `openai.APIConnectionError`, `openai.APITimeoutError`) и серверные (429 через `openai.RateLimitError`, 5xx через `openai.InternalServerError` и прочие `APIStatusError` с `status_code >= 500`). Паузы берутся из `retry_times_sec` по порядку; при исчерпании повторно возникает последняя ошибка. `BadRequestError` и прочие 4xx (кроме 429) возникают сразу, без повторов.

## Ошибки

- `InvalidConfigError` — нет `api_key` (в сообщении имя `OPENAI_API_KEY`).
- Повторяемые ошибки после исчерпания попыток — возникают повторно без изменений.
- Неповторяемые ошибки клиента (400, 401, 403, 404) — возникают на первой попытке.

## Проверяемые примеры

1. `api_key` не задан (monkeypatch убрал `OPENAI_API_KEY` из окружения) → `InvalidConfigError`, в сообщении `OPENAI_API_KEY`.
2. 429 → 200: `httpx.MockTransport` возвращает 429, затем 200 с содержимым `"ok"`; `retry_times_sec=(0.1,)`, поддельная задержка; результат: 2 попытки, `text == "ok"`, `from_cache=False`, задержка вызвана один раз со значением `0.1`.
3. Постоянный 400: ровно 1 попытка, возникает `openai.BadRequestError`.
4. Исчерпание попыток: всегда 500, `retry_times_sec=(0.1, 0.2)` → 3 попытки, возникает `openai.InternalServerError`, зафиксированные задержки `[0.1, 0.2]`.
5. Пиковая одновременность: `rate_max_simultaneous=2`, 6 параллельных вызовов, обработчик фиксирует число активных запросов (не больше 2) и задерживает на 10 мс; все 6 успешны.
6. Минимальная задержка: `rate_min_delay=0.05`, два последовательных вызова, поддельная задержка; второй вызов запрашивает ожидание в `(0.0, 0.05]`.
7. Минутный лимит: `RateLimiter(max_per_minute=2, window_seconds=0.1)` отдельно; три захвата → третий ждёт; зафиксированная задержка ≥ 0.1 минус истекшее время (поддельная задержка мгновенна).
8. Перенос usage: ответ с `usage = {"prompt_tokens": 10, "completion_tokens": 20}` → `Completion(prompt_tokens=10, completion_tokens=20, from_cache=False)`.
9. Перехваченное тело запроса содержит `max_tokens`, равный переданному `max_completion_tokens`, и не содержит поля `api_key`.
10. После прогона с `OPENAI_API_KEY="secret-key-123"` в `caplog` нет записей с ключом.

## Приёмка (строка B3 плана)

Воспроизвести 429 → 200, постоянный 400 и исчерпание попыток. Проверить задержки и пиковую одновременность.
