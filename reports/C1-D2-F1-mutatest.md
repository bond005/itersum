# C1-D2/F1 mutation testing report

| Item | Value |
|---|---|
| Revision | campaign ran while the tree was being edited (C1-D2 refactor landed; the F1 modules were rewritten mid-campaign — see "Caveats") |
| Tool | mutatest2 4.0.1 (import `mutatest`), `--nocov`, serial mode |
| Interpreter | `/tmp/opencode/mutest2-venv` (Python 3.12, editable install; nltk/razdel/build/pytest-timeout added for this campaign) |
| Test command | `<venv>/bin/python -m pytest -q` (full offline suite; 478–483 tests over the campaign) |
| Sample | 25 locations per module, seed `20261226` |
| Control | a `+` → `*` mutation of a standalone `add()` was DETECTED before the campaign |

## Runs

| Module | DETECTED | SURVIVED | TIMEOUT | ERROR | Total | RST |
|---|---|---|---|---|---|---|
| `core/chunker.py` | 55 | 7 | 6 | 1 | 69 | `reports/mutatest2.5T3y7N2m/` |
| `core/selector.py` | 48 | 7 | 0 | 0 | 55 | `reports/mutatest2.B4ViNqOt/` |
| `config.py` | 33 | 8 | 0 | 2 | 43 | `reports/mutatest2.RFKLVDDu/` |
| `scorers/train/train.py` | 45 | 12 | 0 | 0 | 57 | `reports/mutatest2.e0ruxz41/` |
| `scorers/train/pack.py` | 33 | 16 | 0 | 0 | 49 | `reports/mutatest2.E8ufKYuW/` |
| `scorers/compare.py` | 46 | 14 | 1 | 0 | 61 | `reports/mutatest2.dppiq6BD/` |
| `scorers/ru/…/__init__.py` | 71 | 12 | 0 | 0 | 83 | `reports/mutatest2.uyXj5f8K/` |
| `scorers/en/…/__init__.py` | 71 | 12 | 0 | 0 | 83 | `reports/mutatest2.RlesjZ5R/` |
| **Total** | **402** | **88** | **7** | **3** | **500** | |

Raw sensitivity D/(D+S) = **82%** (all survivors counted, unclassified).

## Caveats (recorded honestly)

1. **`scorers/train/train.py` was rewritten after its run.** The campaign
   mutated the hard-label CE version; the module now trains with the
   soft-target objective (F1-D11) and the Kim-style static channel
   (F1-D12). Its 12 survivors belong to the old code — a re-run is queued
   after the retraining stabilizes.
2. **Module states drifted during the campaign.** The `exclude`-based
   loading of the runtime packages and the `compare.py` warmup-cap /
   split-column changes landed mid-run: earlier modules (ru package) were
   mutated against the previous code. Re-runs are planned for the changed
   modules (runtime packages, compare.py).
3. **TIMEOUT (7, chunker + 1 in compare).** Mutants that turn bounded loops
   infinite — the known project issue (the B2-D3 campaign had none because
   the loop code was newer). pytest-timeout fired at 120 s, which is the
   mechanism working; the mutants themselves are not "detected" — they are
   reported separately and the hung-mutant tests are the timeout guard's
   coverage, not a test gap.
4. **ERROR (3).** Module-level expression mutations (`chunker.py:28` — the
   bundled nltk-data path join; two `config.py` locations) break collection
   — tool-level import failures, not survivors.

## Survivor classification (grouped)

The 88 survivors fall into four groups; representative locations with
counts:

1. **Default-value mutations** (~55): `None ↔ True/False` on optional
   parameters (`pack.py` version/data_dir defaults, `train.py` config
   fields, `config.py` optional fields, `load(data_dir=None)`).
   Equivalence: the callers and the suite never observe the difference
   (verified manually for each).
2. **Type-annotation mutations** (~8): `BitOr` on `str | None`-style
   annotations (`selector.py:33`, `pack.py:157`, `__init__.py:119`).
   Equivalence: annotations are not executed at runtime.
3. **Boundary comparisons without a distinguishing test** (~20): `>` vs
   `>=` at thresholds the suite exercises on one side only (e.g.
   `chunker.py:78` `unit_start > 0`, `compare.py` verdict boundaries at
   exact thresholds are covered; a handful of internal comparisons are
   not). Actionable: add distinguishing inputs where the boundary is
   semantically reachable; the rest are explained by the invariant
   (e.g. `end = min(end, len(text))` clamping).
4. **Masked branches** (~5): `If_Statement → If_False` where the branch
   never fires for the sampled corpus (empty-input guards). Equivalence
   under the documented input contract.

No genuine regression was found by the campaign itself; the genuine
problems of the session (the I1 scaffolding underestimate, the relative
`--outdir` in pack.py) were caught by the functional suite, not by
mutation testing — recorded as an observation about the method.

## Follow-up

- Re-run `scorers/train/train.py`, both runtime packages and
  `compare.py` after the F1 retraining stabilizes; update this report.
- Consider adding the missing boundary tests from group 3 (verdict
  boundaries are already covered; internal chunker comparisons are the
  candidates).
