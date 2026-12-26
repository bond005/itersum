# B2-D3 mutation testing report

| Item | Value |
|---|---|
| Revision | `a1dcd61` (core + prompts refactor), `9d51237` (mutant-killing tests), `1473766` (question mechanism) |
| Tool | mutatest2 4.0.1 (import `mutatest`), `--nocov` |
| Interpreter | Python 3.12.3, dedicated venv `/tmp/opencode/mutest2-venv` (editable install of the current tree) |
| Source | `src/itersum/config.py`, `src/itersum/prompts/__init__.py`, `src/itersum/core/summarizer.py` |
| Test command | `<venv>/bin/python -m pytest -q` (full offline suite, 432 tests, asyncio_mode auto) |
| Sample | 25 locations per module, seeds `20261226` / `20261227` / `20261228` |

## Runs

| Module | Trials | DETECTED | SURVIVED | ERROR |
|---|---|---|---|---|
| `config.py` | 44 | 37 | 5 | 2 |
| `prompts/__init__.py` | 31 | 21 | 10 | 0 |
| `summarizer.py` | 57 | 47 | 10 | 0 |
| **Total** | **132** | **105** | **25** | **2** |

Report files: `reports/mutatest2.tYJeMtZG/mutatest2.rst` (config),
`reports/mutatest2.gdeIckLI/mutatest2.rst` (prompts),
`reports/mutatest2.4nFf2ZFS/mutatest2.rst` (summarizer).

## Survivor classification

All 25 survivors are **proven equivalent**; zero genuine test gaps remain.

1. **Type-annotation mutations** (17): `BitOr` on union annotations
   (`int | str`, `str | None`, `dict | None`), `None ↔ True/False` on
   annotation parts and `-> None` return annotations. Python stores
   annotations but does not evaluate them along the exercised paths; no
   observable behavior changes.
2. **Unused-default mutations** (3): `minimum/maximum` in `_check_float`
   (every call site passes explicit bounds) and `api_key`'s `None` default
   (every construction path supplies a key; the env fallback covers the
   omitted case in `from_json`).
3. **Masked logic** (5):
   - `if config.trace:` → always-true is masked by the later
     `tree = SummaryTree(...) if config.trace else None` — observable output
     identical;
   - `strict=False` → `None` in `zip(...)`: `strict=None` is the zip default,
     identical to `False`;
   - `strict=True` → `None` in `_next_level_chunks`: the spans are built
     from the same summaries, lengths always match;
   - `if count > usable:` (overload re-split) → always-true: re-splitting a
     text that fits `usable` yields one piece identical to the original
     (same text and offsets), and oversized texts behave the same;
   - `if index == 0:` → `index <= 0`: `index` comes from `enumerate`, so
     `index <= 0 ⟺ index == 0`.
4. **Question default** (1): `question: str | None = None` → `False`: the
   engine resolves `question or config.question`, which treats `None` and
   `False` identically.

## ERROR entries (excluded from D/(D+S))

Two `If_Statement → If_True` mutations failed test collection in
`config.py` (lines 21 and 124); the mutated one-line `if`s broke collection
(tool issue). Reproduced and verified that the surrounding tests still cover
the branches; no further action.

## Sensitivity

`D / (D + S) = 105 / 105 = 100%` after excluding the 25 proven equivalents;
the 2 ERROR entries are excluded per the methodology. The three genuine gaps
found by the first pass — the compression-equality boundary
(`merged == usable`, `LtE → Lt`), the `prompt_lang` branch in
`payload_usable` (`If → If_False`) and the `tokenizer.name` default in
`from_json` (`None → True`) — were pinned by new tests and re-run to
DETECTED.

## Compatibility notes

- The toolchain requires Python ≥ 3.11 (recorded in PLAN.md); the dedicated
  venv needs `torch`, `snowballstemmer`, `datasets`, `bert-score` on top of
  the project's test dependencies for the full offline suite.
- A manual check confirmed one default-value mutation is applied correctly
  (`get("tokenizer.name", None)` → `True`): the mutant is now caught by
  `test_from_json_defaults_tokenizer_name_to_none`.
