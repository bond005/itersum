# H10-D6a. Offline example: implementation report (milestone 1)

[Русский](H10-d6a-offline_ru.md) · [Milestone contract](../specifications/H10-d6a-offline.md) · [Execution spec](../specifications/H10-execution.md) · [Fixture](../specifications/H10-example.json)

**Milestone 1 of H10, offline only.** The D6a example pipeline is implemented under TDD and verified. This report records the cycle, quality gates and pending work. H10 remains an autonomous study: nothing here imports the `itersum` runtime and no summarization assumptions are made. The fixture numbers are invented; the run supplies no research evidence.

## TDD cycle

1. Red: 6 collection errors — `ModuleNotFoundError: No module named 'itersum.evaluation.h10'` for all seven test modules (the package did not exist yet).
2. Green: minimal implementation of `errors`, `canonical`, `contracts`, `fixture`, `selection`, `tables`, `pipeline` and `scripts/h10.py`; 76 tests passed.
3. Refactor and hardening: two defects found by the tests themselves were fixed along the way:
   - a naive two-pass Pearson treated a constant column of equal floats (0.4 + 0.4 + 0.4 ≠ 1.2 in binary) as non-constant and returned 0.0; replaced with the Welford/Chan online update, which gives an exact zero sum of squares for constants;
   - the manifest select join read `costs[cid]` where a missing calibration must mean "no cost" — fixed to `CostInfo()` defaults.
   - the shared conftest path pointed at `tests/` instead of the repository root — fixed.
4. Coverage hardening: targeted tests for every validation branch; 179 offline tests pass.

## Implemented

- `src/itersum/evaluation/h10/` — outside runtime imports, standard library only (pyarrow loaded lazily for `.parquet`): canonical JSON/SHA-256 (`canonical`), exit-code exceptions (`errors`), the D5a model table and manifest validation (`contracts`), the reduced matrix loader (`fixture`), Pearson and selection with the D5b tie rule (`selection`), table readers and joins (`tables`), orchestration (`pipeline`).
- `scripts/h10.py` — `check --fixture|--manifest`, `select --manifest --language --task --bin`, `run --stage` (documented pending). Default offline; `--live` fails closed. Exit codes 0/2/3/4/5.
- `tests/evaluation/h10/` — 179 offline tests, no network, no model weights.

## Acceptance verification (H10-example.json)

- `check --fixture specifications/H10-example.json --offline` exits 0 and reproduces every `expected` number within 1e−10: `modern=gte:8:full`, `legacy=mnli:19:window`, `development_r=[1, 0.6546536707079771]`, `test_r=[-1, 1]`, H1 = H2 = −2, H3 `null`, `undefined="constant_prefix"`, `confirmatory=false`. The test deliberately reverses the winners and the pipeline reports it.
- `expected` is parsed only by the comparison step; tampering exits 4 with the computed-vs-expected diff.
- Changing test ratings cannot alter selection (pinned by test).
- Reduced mode is accepted only through `check --fixture`; `select` rejects `analysis.reduced=true` and the `--fixture` flag with exit 2.
- A fresh-process import check proves no `torch`/`transformers`; CLI tests run with proxies pointing at a closed port.

## Quality gates

- Default suite (`-m 'not model'`): 765 passed, 13 deselected.
- `ruff check` on the new files: clean. Strict `mypy`: clean (18 files).
- Line coverage of `src/itersum/evaluation/h10` measured separately (the project config omits `evaluation/*`): **99% lines, 99% branches** (941 statements, 2 defensive lines behind `validate_manifest`; branch misses are fall-through paths). Command:

  ```bash
  .venv/bin/python -m pytest tests/evaluation/h10 \
    --cov-config=/tmp/opencode/h10.coveragerc \
    --cov=src/itersum/evaluation/h10 --cov-branch --cov-report=term-missing
  ```

## Mutation testing

mutatest2 4.0.1 in a disposable venv (project `.venv` Python 3.12.3 as the base, setuptools shim per the skill, pyarrow added after the first attempt failed its clean trial). Sample: 25 locations from 622 potentials (4.02%), seed `20261223`, serial dispatch. Raw report: `reports/mutatest2.AZNe123Z/mutatest2.rst`. Control mutation (`a + b` → detected) passed.

53 trials: **47 DETECTED, 6 SURVIVED**, no timeouts or errors. Survivor analysis:

1. `selection.py:25:63` — annotation `float | None` → `None`→`False`: equivalent; annotations are strings under `from __future__ import annotations` and are never evaluated.
2. `selection.py:108:11` — annotation union `|`→`&`: equivalent, same reason.
3. `selection.py:108:43` — default `costs=None`→`False`: equivalent; `cost_map = costs or {}` maps both to `{}`.
4. `tables.py:97:14` — `set(required) | set(optional)` → `^`: equivalent on the admissible domain; required and optional tuples are disjoint at every call site.
5. `tables.py:153:8` — artifact guard `If_False`: test gap. Added `test_build_selection_input_rejects_bad_artifact_entry`; a controlled mutation in the working copy makes it fail (AttributeError), reverted afterwards — sensitivity confirmed.
6. `tables.py:236:8` — reference-check `continue` `If_False`: test gap. Added `test_select_manifest_validation_task_without_reference_text`; a controlled mutation makes it fail (InvalidInputError) — sensitivity confirmed.

After the two fixes the sample has no unresolved survivors: **47 / (47 + 0) = 100%** sensitivity on this sample (96% counting the two pre-fix gaps). The full suite was re-run after each revert.

## Deviations and environment notes

- The system interpreter lacks `tiktoken`; all runs use the project `.venv` (Python 3.12.3, pytest 9.2.0).
- The wrapper from the test-quality skill runs the whole suite per mutation; per the skill, mutatest2 was invoked directly with the scoped command `pytest -q tests/evaluation/h10` in a disposable venv (`mutatest2==4.0.1`, setuptools, pyarrow), with the documented site-packages `pyproject.toml` shim. A control mutation (`a + b` → detected) passed.
- First mutation attempt failed on the clean trial because pyarrow was missing in the fresh venv; installed and re-run.

## Pending (milestone 2+)

`run --stage` (sources, split, generate, translate, compare, review, aggregate) needs the D4a register and provider adapters; its implementation contract is [H10-d6a-stages.md](../specifications/H10-d6a-stages.md) (milestone 2). D5a scoring adapters (tokenizers, window/prefix encodings, F1), D5b resampling and intervals, `freeze`/`test`/`export`/`verify` for manifest runs, preference accuracy, and the pilot itself remain pending. Live provider calls stay closed until manifests are approved.
