# A5: Mutation testing report (mutatest2)

[Русский](A5-mutatest_ru.md) · PLAN row A5 · date: 2026-12-23

Tool, versions, sample and the classification of all survivors, as required by PLAN A5. The raw tool output is `reports/A5-mutatest.rst`.

## Environment

| Item | Value |
|---|---|
| Tool | mutatest2 4.0.1 (PyPI dist `mutatest2`, import name `mutatest`) |
| Interpreter | Python 3.12.3 in a dedicated venv (`/tmp/opencode/mutest2-venv`), built with `virtualenv` (the system Python lacks `ensurepip`) |
| Source | `src/itersum` |
| Test command | `<venv>/bin/python -m pytest -q` (an absolute interpreter path is required; see compatibility notes) |
| Sample | 25 locations, seed `20261223`, `--nocov` |
| Test suite | 133 offline tests |

Mutation testing runs outside the dev environment and outside CI (the toolchain requires Python ≥ 3.11, which is also why the project floor was raised; recorded in PLAN.md). Run it with:

```bash
/tmp/opencode/mutest2-venv/bin/mutatest -s src/itersum \
  -t "/tmp/opencode/mutest2-venv/bin/python -m pytest -q" \
  -n 25 -r 20261223 --nocov -o reports/A5-mutatest.rst
```

## Results

| Category | Count |
|---|---|
| Total trials | 41 |
| DETECTED | 28 |
| ERROR (effectively killed, see below) | 2 |
| TIMEOUT | 0 |
| SURVIVED | 11 |

**Mutation score** (formula of the `test-quality` skill: `D / (D + S)` after excluding proven equivalent and confirmed-unapplied mutants): **28 / (28 + 0) = 100%**. Ten survivors are provably equivalent and excluded; one is a confirmed unapplied mutation (tool defect; applied manually, the suite kills it) and excluded. The 2 ERROR trials are reported separately below — both were reproduced by hand and also break the suite.

## Survivors: classification

### Equivalent mutants (excluded, 10)

| Location | Mutation | Why equivalent |
|---|---|---|
| `config.py:37` | `float \| None` annotation, `\|`→`&` | Annotations are strings (`from __future__ import annotations`); the code never reads `__annotations__` |
| `config.py:39` | default `minimum_exclusive=False` → `None` | `None` is falsy in the ternary condition; identical behavior |
| `config.py:50` | `-> None` return annotation → `True` | Annotation-only |
| `config.py:74` | `base_url == ""` → `base_url <= ""` | For strings, `s <= ""` is true exactly when `s == ""` (empty string is minimal) |
| `result.py:8` | `if TYPE_CHECKING:` → `True` | The guarded import is used only in string annotations; no runtime effect |
| `storage.py:110` ×3 | `str \| None` / `DiskResponseCache \| None` annotations | Annotation-only |
| `tokens.py:122:23`, `123:32` | attribute annotations `\|`→`^` | Annotation-only |

### False survivor (tool defect, 1)

`summarizer.py:23` — default argument `client: ... = None` → `True`. mutatest2 4.0.1 does not apply mutations to default argument values: the trial ran against unmutated code. Applying the mutation by hand makes `tests/test_summarizer.py::TestSinglePass::test_engine_builds_its_own_client_with_cache` fail, so the suite kills it. Recorded as a tool issue, not a test gap.

### ERROR trials (effectively killed, 2)

- `config.py:96` — `TokenizerConfig` decorator `frozen=True` → `False`: the frozen `SummarizerConfig` then fails at class creation (`ValueError: mutable default ... use default_factory`) and every test module errors at collection. Verified by hand.
- `tokens.py:28` — `Path / "data"` → `+`: `TypeError` at import, collection errors everywhere. Verified by hand.

## Tool compatibility issues (recorded separately)

1. **mutatest 3.1.0 (the original tool) is unusable with the dev toolchain**: it pins `coverage>=4.4,<6.0`, which conflicts with pytest-cov 7 (needs coverage ≥ 7.10). Superseded by mutatest2.
2. **mutatest2 4.0.1 wheel does not ship its own `pyproject.toml`**, which its CLI reads at startup (only for `--version` metadata). Workaround: a minimal `pyproject.toml` placed in `site-packages/`.
3. **Undeclared `setuptools` dependency**: the CLI imports it at startup; Python 3.12 venvs do not include setuptools by default.
4. **Default argument values are not mutated** (see the false survivor above).
5. **The test command must be an absolute interpreter path** (`.../bin/python -m pytest`): mutatest2 resolves a bare `pytest` from `PATH`, which picked a different interpreter on this machine.
6. System Python 3.12 on this machine lacks `ensurepip`; the venv was created with `virtualenv`.

## Conclusion

All behaviorally relevant mutants in the sample are killed. No test gaps found in this sample. The remaining noise comes from annotation-only mutants, which will be revisited when the sample is extended (PLAN A5 suggests budget boundaries, source coverage and winner selection; the latter two arrive with C1 and D4).

## C1 sample (2026-12-23)

After the chunker landed, its module was sampled separately: `src/itersum/core/chunker.py`, 10 locations, seed `20261223`, 159-test suite.

| Category | Count |
|---|---|
| Total trials | 24 |
| DETECTED | 19 |
| TIMEOUT | 3 |
| SURVIVED | 2 |

**Score: `19 / (19 + 0) = 100%`** (survivors proven equivalent and excluded; the 3 timeouts are mutant-induced hangs reported separately — the suite no longer terminates on them).

Survivors (equivalent):

- `chunker.py:73` — `after < n` → `after != n`: `after` starts below `n` and only increments by one, so `!= n` and `< n` agree on every reachable state.
- `chunker.py:186` — `first_new == cursor` → `>=`: `first_new` never exceeds `cursor`, so `>=` and `==` agree on every reachable state.

Timeouts (mutant-induced infinite loops; the suite no longer terminates):

- `chunker.py:71` — `ender_end += 1` → `*= 1`: the ender-scan loop stops advancing.
- `chunker.py:154` — `low < high` → `<=`: the bisect in `_largest_prefix_within` spins at `low == high`.
- `chunker.py:169` — `offset += len(piece)` → `-=`: corrupted spans drive the assembly into a pathological path.

Actions taken: `pytest-timeout` added to the dev toolchain (`timeout = 120` in pyproject) so a hung test fails in CI instead of blocking it. Lesson added to the `test-quality` skill: redirect mutation runs to a file, never pipe them through `head` (SIGPIPE aborts the tool before it writes the report).

## C2 sample (2026-12-24)

After the level-processing machinery landed, `src/itersum/core/summarizer.py` was sampled: 10 locations, seed `20261224`, 172-test suite.

| Category | Count |
|---|---|
| Total trials | 30 |
| DETECTED | 29 |
| SURVIVED | 1 |

**Score: `29 / (29 + 0) = 100%`** (the survivor is proven equivalent).

The first run exposed three real assertion gaps, all fixed by added tests:

- `frozen=True` on the internal `LevelSummary`/`LevelResult` dataclasses was not asserted anywhere (mutants `frozen → False` survived) — an immutability test was added.
- `target_words = max(30, int(n * WORDS_PER_TOKEN))` was unpinned in both prompt paths (mutants `* → +` and `* → **` survived because all test texts were too small to move the `max(30, …)` clamp) — tests now render prompts for ~60-token inputs and assert the exact `about N words` hint.

Survivor (equivalent): `summarizer.py:57` — the `CachedAsyncOpenAI | None` annotation (`|` → `&`): annotations are strings under `from __future__ import annotations` and never read at runtime.

## C3 sample (2026-12-24)

After the recursion loop landed, `src/itersum/core` was sampled: 12 locations, seed `20261224`, 185-test suite.

| Category | Count |
|---|---|
| Total trials | 41 |
| DETECTED | 39 |
| TIMEOUT | 2 |
| SURVIVED | 0 |

**Score: `39 / (39 + 0) = 100%`**, no survivors.

The first run exposed five assertion gaps, all fixed:

- `Span` immutability (`frozen=True` was unasserted);
- `tree is None` on hierarchical results (the C4 contract, asserted only on the single-step path);
- the single-step boundary `n == usable` (all tests used clearly-smaller or clearly-larger inputs, so `<=` vs `<` survived);
- the stagnation equality `compression >= min_compression_ratio` (tests only produced ratios strictly above the threshold, so `>=` vs `>` survived) — now a test sets the threshold to the exact ratio;
- the cache instance reuse in `_get_client` (`if self._cache is None` was invisible because injected clients bypass it) — now asserted via a recording factory.

The 2 timeouts are mutant-induced infinite loops (the overlap-drop rescue condition in `chunker.split` and the ender-scan slice): the suite does not terminate on them; `pytest-timeout` turns such hangs into CI failures. Reported separately, as required.

## C4 sample (2026-12-24)

After trace + recovery landed, `src/itersum/core/summarizer.py` was sampled: 12 locations, seed `20261224`, 190-test suite.

| Category | Count |
|---|---|
| Total trials | 37 |
| DETECTED | 33 |
| SURVIVED | 4 |

**Score: `33 / (33 + 0) = 100%`** after exclusions. The first run exposed one real gap: the `end` position of the last level-(k+1) chunk was asserted nowhere (`len(chunks) - 1` → `len(chunks) * 1` survived); position assertions were added to the re-split test.

Survivors (excluded):

- `summarizer.py:78` — the `client = None` default: the known mutatest2 defect (default argument values are not mutated); verified manually — the suite kills the applied mutation.
- `summarizer.py:89` — `n_candidates > 1` → `!= 1`: the config guarantees `n_candidates >= 1`, so the two agree on every reachable state.
- `summarizer.py:124` — `level + 1 >= max_depth` → `==`: `level` increments by one and the loop breaks at the equality, so `>` is unreachable.
- `summarizer.py:352` — `index == 0` → `<= 0`: `index` is a list position, never negative.

## D1 sample (2026-12-24)

After candidate generation landed, `src/itersum/core/selector.py` was sampled: 12 locations, seed `20261224`, 204-test suite.

| Category | Count |
|---|---|
| Total trials | 25 |
| DETECTED | 23 |
| SURVIVED | 2 |

**Score: `23 / (23 + 0) = 100%`** — both survivors are annotation-only mutants (the `str | None` return annotation of `reject_candidate` and the `-> None` annotation of the constructor), provably equivalent.

The first run exposed two real assertion gaps, fixed:

- `run >= 3` → `== 3` survived because no test used a trailing run of 4; a 4-run case was added.
- `CandidateResult` frozen-ness was unasserted; an immutability test was added.

Also recorded: candidate generation is lazy in D1 (stops at the first valid candidate); the spec notes that D4 (scoring) will require generating all N.

## D2 sample (2026-12-24)

After the grammar scorer landed, `src/itersum/scoring` was sampled: 12 locations, seed `20261224`, 217-test suite.

| Category | Count |
|---|---|
| Total trials | 23 |
| DETECTED | 21 |
| SURVIVED | 2 |

**Score: `21 / (21 + 0) = 100%`** — both survivors are provably equivalent:

- `grammar.py:35` — the `-> None` constructor annotation.
- `grammar.py:39` — `language == "ru"` → `>= "ru"`: the constructor validates the language first, so only `"ru"`/`"en"` reach the comparison, where `>=` and `==` agree.

The first run exposed one real test-design gap: the fake pipeline ignored its kwargs, so `truncation=True` → `None` survived (the same class as the `add_special_tokens` gap from C1). The fake now asserts the full call contract (`truncation=True`, `top_k == len(id2label)`, `batch_size=32`, `max_length=512`).

## D3 sample (2026-12-24)

After the readability scorers landed, `src/itersum/scoring` was re-sampled (grammar + readability + proxy): 12 locations, seed `20261224`, 231-test suite.

| Category | Count |
|---|---|
| Total trials | 39 |
| DETECTED | 38 |
| SURVIVED | 1 |

**Score: `38 / (38 + 0) = 100%`** — the survivor is the known annotation mutant (`grammar.py:35`, the `-> None` constructor annotation), provably equivalent. Both new modules (`readability.py`, `proxy_ru.py`) came out with zero survivors on the first run.

## D4 sample (2026-12-24)

After composite selection landed, `src/itersum/core/selector.py` was sampled: 12 locations, seed `20261224`, 247-test suite.

| Category | Count |
|---|---|
| Total trials | 27 |
| DETECTED | 23 |
| SURVIVED | 4 |

**Score: `23 / (23 + 0) = 100%`** — all four survivors are provably equivalent:

- `selector.py:32` and `:74` — `str | None` / `-> None` annotations.
- `selector.py:39` — the defensive `if spans:` guard in `reject_candidate`: empty inputs return `"empty"` before it, so the guard is unreachable otherwise.
- `selector.py:139` — `strict=True` in `zip(accepted, scored)`: the `score_batch` contract guarantees equal lengths.

The first run exposed one real gap: the trailing-run counter compared sentences with `==`, and a lexicographically smaller earlier sentence would extend the run under `<=`. A regression case was added («Ба. Итог. Итог.» must pass; the initial «А.» variant is unusable because the initial heuristic protects «А.» from splitting — the test was corrected twice).
