# itersum

[Русский](README_ru.md)

Python library for hierarchical (recursive) map-reduce summarization of long Russian and
English texts with small language models that have a limited context window.

Status: specification and project skeleton. The public API is defined in
`specifications/B1-api.md`; releases follow [the development plan](specifications/PLAN.md).
License: Apache License 2.0 (see `LICENSE`).

## Development

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest tests/test_packaging.py   # one offline test
.venv/bin/pytest                           # the whole offline suite
.venv/bin/ruff check src tests
.venv/bin/mypy
```

The default `pytest` run executes only offline tests (marker `offline`). Tests that need
model weights or network are marked `model` and run explicitly with `pytest -m model`.

## Example

Single-pass summarization (release 0.1.0, `n_candidates = 1`) against any
OpenAI-compatible endpoint:

```bash
OPENAI_BASE_URL=http://localhost:8000/v1 OPENAI_API_KEY=dummy \
OPENAI_MODEL=gpt-4o-mini python examples/single_pass.py
```
