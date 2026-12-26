# A3: Packaging and CI

[Русский](A3-packaging_ru.md) · PLAN row A3

Goal: set up the package skeleton and toolchain for Python ≥ 3.11: `pyproject.toml`, Ruff, strict mypy, pytest with pytest-asyncio, and CI on Linux 3.11–3.13. Offline tests are separated from model checks. A wheel installs in a clean environment; the suite runs offline without downloading large or non-standard weights/data — small standard tokenizer data may be bundled in the wheel (decided 2026-12-26: nltk punkt_tab english, ~200 KB, for the C1 chunker; C1-D2).

The floor was raised from §8's ≥ 3.10 to ≥ 3.11 before the first release (recorded in PLAN.md): the mutation-testing toolchain for A5 (mutatest2) requires Python ≥ 3.11, and the library is not yet published.

## Decisions

| Topic | Decision |
|---|---|
| Build backend | hatchling; src layout (`src/itersum/`); version `0.1.0.dev0` |
| Base dependencies | `openai>=3.0,<4`, `httpx2>=2.0`, `tiktoken>=0.7` (tiktoken required per A2 D3) |
| Extras | `scoring` (torch, transformers); `eval` (bert-score, rouge-score); `med-eval` (radgraph, bleurt from git); `dev` (build, mypy, pytest, pytest-asyncio, pytest-cov, ruff). mutatest2 is not a dev dependency: it runs in a dedicated Python ≥ 3.11 venv (A5) |
| Lint | Ruff, rules E/F/W/I/UP/B/SIM, line length 100, target py311, `src` and `tests` checked, format enforced |
| Types | mypy `strict = true`, py3.11, checks `src` and `tests` |
| Tests | pytest; `asyncio_mode = "auto"`; markers `offline` (default suite) and `model` (weights/network); default addopts `-m "not model"`; model tests run explicitly with `-m model` |
| Coverage | pytest-cov with branch coverage, source `src/itersum`, `evaluation/` omitted until E2; no fail-under in config (A4 measures `core/` and `scoring/` separately) |
| CI | GitHub Actions, Ubuntu, Python 3.11/3.12/3.13: lint job (ruff, mypy) + offline test job; model-test job only on manual `workflow_dispatch` |
| License metadata | Apache-2.0, decided 2026-12-23 (the repository LICENSE already carries it; §8 said MIT, the deviation is recorded in PLAN.md). G3 verifies consistency across LICENSE, pyproject and README |
| Model checks | Excluded from CI default. Scripts that download weights (Appendix A) live in `scripts/` and are not part of the test suite |

## Layout

```
pyproject.toml
.github/workflows/ci.yml
src/itersum/__init__.py       # docstring, __version__
tests/test_packaging.py       # A3 smoke tests
```

## Testable examples

1. `pip install -e ".[dev]"` in a clean venv (Python 3.11) succeeds; `python -c "import itersum"` works.
2. `pytest tests/test_packaging.py` passes offline: no HTTP, no model load, no `OPENAI_*` env needed.
3. `pytest` with default addopts collects and runs only offline tests.
4. `ruff check src tests`, `ruff format --check src tests` and `mypy` pass.
5. `python -m build` produces a wheel; installing the wheel in a clean venv prints `0.1.0.dev0`; importing `itersum` loads neither `torch` nor `transformers`.
6. The import guard runs in a subprocess, so it stays valid in a session where other tests load torch (B5 acceptance: scoring models stay unloaded).

## Acceptance (PLAN A3)

Install the wheel in a clean environment. Run offline without weights or network. Verify README commands for one test and the suite.
