# itersum

[English](README.md)

Библиотека на Python для иерархической (рекурсивной) саммаризации длинных русских и
английских текстов по схеме map-reduce с помощью малых языковых моделей с ограниченным
контекстным окном.

Состояние: спецификация и каркас проекта. Публичный API определён в
`specifications/B1-api_ru.md`; порядок выпусков — в [плане разработки](specifications/PLAN_ru.md).
Лицензия: Apache License 2.0 (см. `LICENSE`).

## Разработка

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest tests/test_packaging.py   # один офлайн-тест
.venv/bin/pytest                           # весь офлайн-набор
.venv/bin/ruff check src tests
.venv/bin/mypy
```

Обычный запуск `pytest` выполняет только офлайн-тесты (маркер `offline`). Тесты, которым
нужны веса моделей или сеть, помечены маркером `model` и запускаются явно: `pytest -m model`.

## Пример

Одношаговая саммаризация (версия 0.1.0, `n_candidates = 1`) через любую OpenAI-совместимую
конечную точку:

```bash
OPENAI_BASE_URL=http://localhost:8000/v1 OPENAI_API_KEY=dummy \
OPENAI_MODEL=gpt-4o-mini python examples/single_pass.py
```
