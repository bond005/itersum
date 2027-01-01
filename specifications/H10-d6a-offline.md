# H10-D6a. Offline example: implementation contract (milestone 1)

[Русский](H10-d6a-offline_ru.md) · [Protocol D1](H10-natural-answers.md) · [Execution D5–D6](H10-execution.md) · [Fixture](H10-example.json)

**Milestone contract.** Decomposition, module interfaces, edge cases and acceptance tests for the first H10 implementation step: the offline D6a example. The semantic contract stays in [H10-execution.md](H10-execution.md) D6a; this document records how the code is split and what the tests pin down. H10 remains an autonomous study; nothing here imports the `itersum` runtime (`core`, `scoring`) or assumes a summarization use case.

## Scope

Implemented and verified in this milestone:

- `check --fixture specifications/H10-example.json --offline` — validates the reduced matrix, selects modern and legacy configurations on `development`, checks frozen winners on `validation`, evaluates the contrasts on `test`, and compares everything against `expected` read only after computation. Accepts the fixture only through `--fixture`.
- `check --manifest <path> --offline` — validates an `H10.1` manifest: known fields only, required fields, phase, seed, hashes, model revisions against the D5a table, budget caps and approval. No network calls.
- `select --manifest <path> --language <l> --task <t> --bin <b> --offline` — joins `tasks`, `pairs`, `labels` and `scores` tables referenced by the manifest, restricts the matrix to the requested cell and the `development` split, selects modern/legacy/overall winners with the D5b tie rule and writes `selection.json`.
- `run --stage <stage>` — deliberately pending: returns exit code 2 with an explanation. Stages `sources`…`verify` need the D4a register and provider adapters; they are milestone 2. This is a documented pending path, not a silent stub.

Not in this milestone: live provider calls (`--live` fails closed), D5b resampling and intervals, `freeze`/`test` for manifest runs, preference accuracy, the fourth generator, `export`/`verify`.

## Modules

Work lives in `src/itersum/evaluation/h10/` (outside runtime imports), a thin command `scripts/h10.py`, tests `tests/evaluation/h10/`. Standard library only; `pyarrow` is imported lazily for `.parquet` score tables.

| Module | Responsibility |
|---|---|
| `errors.py` | `H10Error` hierarchy and exit codes: `InvalidInputError` → 2, `BudgetError` → 3, `IntegrityError` → 4, `NoEligibleChoiceError` → 5; unhandled exceptions also exit 4. |
| `canonical.py` | Canonical JSON per D6a (UTF-8, NFC, sorted keys, `ensure_ascii=False`, `separators=(',',':')`, no NaN, no trailing LF) and hex SHA-256; rejects non-string keys and non-finite floats. |
| `contracts.py` | The D5a model table (ID, revision, languages, layers, limit, fixed benchmark layers) and `validate_manifest`: unknown field, missing field, bad phase/seed, incompatible revision, missing budget caps, unapproved external expenditure, adapter declaration for unknown models. |
| `fixture.py` | Loads and validates the reduced matrix of `H10-example.json` (`purpose=offline_contract_only`), parses `model:layer:mode` IDs, checks row arity, splits, duplicates and finiteness. `expected` is parsed only by the comparison step. |
| `selection.py` | Two-pass Pearson `r` (constant column → `None`), modern/legacy/overall winner selection on one split with the D5b tie rule (lower p95 latency, then peak memory, then lexicographic `(model,revision,layer,mode)`), validation checks, test evaluation and contrasts H1–H5. |
| `tables.py` | JSONL and (lazy pyarrow) parquet readers, join of `scores → pairs → labels → tasks`, duplicate-key, incomplete-matrix and test-ID enforcement. |
| `pipeline.py` | `check_fixture`, `check_manifest`, `select_offline` orchestrators; writes `check.json`, `selection.json`; compares computed values with `expected` within 1e−10. |

## CLI

```bash
python scripts/h10.py check --fixture specifications/H10-example.json [--out PATH]
python scripts/h10.py check --manifest runs/H10/pilot/manifest.json [--out PATH]
python scripts/h10.py select --manifest runs/H10/main/manifest.json --language ru --task grounded_qa --bin long [--out PATH]
python scripts/h10.py run --manifest runs/H10/pilot/manifest.json --stage sources --resume
```

Default is offline; `--live` exists but every path that would require the network exits with code 2. The fixture must run offline: `--fixture` with `--live` is an invalid input. Without `--out`, results go to stdout. Exit codes: 0 success, 2 invalid input or permissions, 3 budget/external failure, 4 integrity failure, 5 no eligible choice.

Reduced mode (`purpose=offline_contract_only`) is accepted only by `check --fixture`; a manifest-based run that references reduced data is rejected with code 2.

## Fixture semantics

The fixture has `split, group_id, item_id, target, scores` rows. `target` plays `quality` on `development` and the human rating on `test`. Selection reads `development` rows only; changing any `test` value cannot change the winner. `validation` rows check the frozen winners but never replace them. Winners: maximize Pearson `r(F1,target)` separately among modern (`gte`, `bge`) and legacy (`mbert`, `xlmr`, `mnli` EN, `rosberta` RU) configurations; the overall best is also recorded. A constant column gives `None` and can never win; no finite `r` anywhere gives exit 5.

Contrasts on `test` (paired by row): `H1 = r(M) − r(L)`, `H2 = r(M) − r(W(M))`, `H3 = r(W(M)) − r(T(M))`, where `W(M)` and `T(M)` are the `window` and `prefix` modes of the winning modern model and layer. If any operand column is constant, the contrast is `null` and the reason is recorded as `constant_<mode>`. H4 and H5 need the B track or length bins absent from the fixture and are omitted with reason `not_applicable`. Per-contrast decisions for H1/H2: difference above `δ` → `gain_supported`, at or below → `gain_ruled_out`, `null` → `undefined`; `confirmatory` is true only when both H1 and H2 are `gain_supported`. This point-estimate reading is fixture-only; production decisions require the D5b intervals.

`expected` is compared after computation, key by key: strings and booleans exactly, numbers and numeric lists elementwise within 1e−10, `null` exactly. Any mismatch exits with code 4. Extra computed keys are allowed.

## Edge cases

- Manifest: unknown field, missing required field, `phase` outside `smoke/pilot/main`, non-integer `seed`, known model with a different revision, missing token or monetary caps, a model with nonzero price but no approval, an unknown model without the D5a adapter declaration, `split_sha256` present before splitting is allowed but recorded.
- Fixture: unknown top-level field, wrong `schema`, model outside the D5a table, mode invalid for the model (`full` only for modern models, `prefix` only for modern), row arity mismatch, duplicate `(group_id,item_id)`, non-finite `target` or score, empty rows.
- Selection: duplicate `(pair_id,model,revision,layer,mode)` key → 4; missing score for a required cell → 2; a `test` row reaching selection → 4; tie rule prefers lower p95 latency, then peak memory, then lexicographic order; undefined columns never win; equal texts both sides are irrelevant here (scoring itself is D5a, later milestone).
- Tables: JSONL with wrong or extra fields, non-UTF-8, missing file, `.parquet` without pyarrow installed → 2.

## Acceptance tests

Offline pytest tests under `tests/evaluation/h10/`, default markers, no network, no model weights, no `torch`/`transformers` imports.

| Test module | Pins down |
|---|---|
| `test_canonical.py` | sorted keys, NFC normalization, `ensure_ascii=False`, `separators`, no trailing LF, NaN/Inf rejection, non-string keys, known SHA-256 vector. |
| `test_errors.py` | exception → exit code mapping, unhandled → 4. |
| `test_contracts.py` | D5a table matches H10-execution revisions and limits; manifest validation cases from edge cases above. |
| `test_fixture.py` | valid fixture loads; every rejection case; `expected` not parsed during load. |
| `test_selection.py` | Pearson values `1`, `-1`, `0.6546536707079771` within 1e−10; constant → `None`; tie rules; all-undefined → exit 5; validation never replaces winners; test rows cannot alter selection. |
| `test_pipeline.py` | full fixture check exits 0 and reproduces every `expected` number; tampered `expected` exits 4; reduced mode rejected for manifest `select`; manifest `select` joins and rejects duplicate/incomplete/test-ID inputs. |
| `test_cli.py` | subprocess runs of `check`/`select`/`run` with the documented syntax and exit codes; fresh-process import check proves no `torch`/`transformers`; HTTP proxy pointed at a closed port proves no network. |

Verification after implementation: default pytest suite (plus `-m 'not model'`), `ruff`, strict `mypy` on the new files, line coverage of `src/itersum/evaluation/h10` reported separately (≥85%), and a scoped mutatest2 sample per the project rules with a survivor analysis.

## Status tracking

`reports/H10-d6a-offline.md` and `reports/H10-d6a-offline_ru.md` record the TDD cycle, coverage and mutation results. PLAN and the H10 status lines are updated in both languages after the milestone passes.
