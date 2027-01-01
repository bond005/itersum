# H10-D6a. Run stages and providers: implementation report (milestone 2)

[Русский](H10-d6a-stages_ru.md) · [Milestone contract](../specifications/H10-d6a-stages.md) · [Execution spec](../specifications/H10-execution.md) · [Offline milestone 1](H10-d6a-offline.md)

**Milestone 2 of H10, offline.** The `run --stage` pipeline (`sources`, `split`, `generate`, `translate`, `compare`, `review`, `aggregate`), the injectable provider layer with budget reservations and retries, the event/attempt logs and the `run` dispatcher with `--resume` and `--live` gating are implemented under TDD and verified. Only fake providers ship; live adapters arrive in milestone 3, and live calls stay blocked until an approved manifest passes `check`.

## TDD cycle

1. Red: collection errors for `test_providers`/`test_logs`/`test_stages_*`/`test_run` — the modules did not exist yet.
2. Green: minimal implementation of `providers`, `logs`, `stages` (seven stages), `run`, CLI wiring; the suite turned green stage by stage.
3. Defects found by the tests themselves and fixed along the way:
   - `TokenBudget.settle(..., actual=None)` originally released the reservation; the contract keeps missing usage reserved — fixed to a no-op.
   - the translate defect list was appended after the JSON payload and broke the input parse; it now travels inside the user JSON as a `defects` field.
   - the review ID from the D4a formula (`item, judge, instruction version, variant, order`) collided for views 0 and 2 (same order RC); the ID now includes the SHA-256 of the view instruction text.
   - failed/pending pairs share one cell key; the generate stage now replaces non-ok rows of the same `(task, origin)` cell on resume instead of duplicating them.
   - counts in `translate` could double-increment for two failing translators; per-task outcome tracking fixed it.

## Implemented

- `providers.py` — `ProviderSpec`/`Usage`/`ProviderResult`/`CallFingerprint`, I1-style `check_send`, `require_live`, `TokenBudget` (reservation and settlement), `with_retries` (429/5xx/timeout with `Retry-After`, malformed output retried once with doubled reserve), deterministic `FakeProvider` that records rendered inputs.
- `logs.py` — `EventLog` (flush at start, item, ≥60 s heartbeat, exit; forbidden text/secret fields) and `AttemptLog`; both rewrite atomically via temp file + rename.
- `stages.py` — `run_sources` (register → sources with raw/clean hashes, normalization, rights, exclusions), `run_split` (connected components by QID/topic/hash/parents/5-gram Jaccard ≥0.85, `42:`-hash assignment 50/20/30, reserved topics, pilot phase, immutable map, `fill_quotas`), `run_generate` (ordinal evidence IDs, reference never exposed, pre-send context check → cell unavailable, rights gate for external providers, refusal/wrong-language flags in `lineage`), `run_translate` (section/paragraph segmentation ≤4,096 tokens, oversized paragraph rejected before calls, ID exactness with defect-list retry, second-failure exclusion, second translator on every Nth QID, `translation_check` reviews), `run_compare` (linked/same-class/different-domain candidates, length ratio [0.67, 1.5], hash-order picks, infeasible anchor → pending + exclusion, hard/easy strata, canonical pair order), `run_review` (blinded A/B views RC/CR/RC and C orders LR/RL with canonical mapping back, JSON-only verdicts, Booleans and 11 rejected, masking with substitution logs), `run_aggregate` (per-judge median/10, `quality=(mistral+glm)/2`, six-of-six rule, B facts medians, C consensus of four including ties, `insufficient` indeterminate, human mean and `human_choice` by agreement).
- `run.py` — artifact resolution, budgets from manifest caps and model prices, providers by role (offline factory, `LIVE_ADAPTERS` for `--live`), D6a bin budgets, `state.json` per-stage manifest hash (changed input without a new revision exits 4), events with mode and resume flags.
- `scripts/h10.py` — `run --manifest --stage [--resume] [--offline|--live]` with the documented exit codes; `--live` exits 3 until live adapters exist.
- Tests: 336 offline tests under `tests/evaluation/h10/` (no network, no model weights, no `torch`/`transformers`).

## Quality gates

- Scoped suite `tests/evaluation/h10`: 336 passed. Default suite plus `-m 'not model'`: 922 passed, 13 deselected.
- `ruff check` on `src/itersum/evaluation/h10`, the tests and `scripts/h10.py`: clean. Strict `mypy`: clean (33 files).
- Line coverage of `src/itersum/evaluation/h10` measured separately: **92% lines, 89% branches**; per module: `stages` 86%, `run` 85%, `providers` 97%, `logs` 98%, the milestone-1 modules unchanged at 99–100%. Command:

  ```bash
  .venv/bin/python -m pytest tests/evaluation/h10 \
    --cov-config=/tmp/opencode/h10.coveragerc \
    --cov=src/itersum/evaluation/h10 --cov-branch --cov-report=term-missing
  ```

## Mutation testing

mutatest2 4.0.1 in a disposable venv (project `.venv` Python 3.12.3 as the base via `virtualenv` — `ensurepip` is unavailable; `tiktoken` added because importing the `itersum` package pulls it in; the site-packages `pyproject.toml` shim per the skill). Scoped command `pytest -q tests/evaluation/h10`. Sample: 25 locations from 1,659 potentials (1.51%), seed `20270101`, serial dispatch. Control mutation (`a + b` → detected) passed.

Final run: **71 trials, 66 DETECTED, 5 SURVIVED**, no errors or timeouts; sensitivity on the sample **66 / (66 + 0) = 100%** (all survivors proven equivalent). Raw report: `reports/mutatest2.iQOxGgQC/mutatest2.rst`. Earlier runs of the same sample surfaced seven test gaps; each got a distinguishing test and the rerun confirmed DETECTED:

- `run.py:144` (`!=` → `>`): `state.json` hash comparison — both orderings now tested;
- `stages.py:818` (`or` → `and`): non-string generator output now counts as malformed;
- `stages.py:830` (`*` → `+`): the reserved-output remainder after a doubled retry is now pinned exactly;
- `stages.py:1975` (`!=` → `<`): pending pairs excluded from review; `tables.py:232` (`!=` → `<`): both candidate-language mismatch orderings tested;
- `stages.py:2387` (facts write `If_True`): A items assert no `facts.jsonl`;
- `selection.py:251` (`r_modern is None` reason): constant modern on test now pinned.

Survivor analysis:

1. `pipeline.py:87:80` (`None` → `False`): the `else None` of the fixture `overall` ternary is unreachable — an all-undefined selection raises `NoEligibleChoiceError` before it. Equivalent (dead branch).
2. `pipeline.py:250:16` (`==` → `>=`): `result["status"] == "ok"` with statuses in {`ok`, `invalid`}; `"invalid" >= "ok"` is false, so `>=` selects exactly `ok`. Equivalent on the admissible domain.
3. `providers.py:115:40` (`None` → `False`): the `-> None` return annotation; annotations are strings under `from __future__ import annotations` and are never evaluated. Equivalent.
4. `run.py:152:68` (`None` → `False`): same annotation equivalence in `_record_state`.
5. `run.py:236:9` (`==` → `>=`): `stage == "translate"`; every other stage name sorts before `"translate"`, so `>=` matches exactly `"translate"` on the admissible domain. Equivalent.

## Deviations and environment notes

- Token counting uses a character-length placeholder (`tokenizer_for`) in `generate`/`translate` until the live adapters render per chat template and count with the real tokenizer (milestone 4); `texts.lengths` is keyed `chars` in offline runs. The D5a tokenizers arrived in milestone 3 and now serve the `score` stage (see the [scoring contract](../specifications/H10-d6a-scoring.md)).
- The compare stage proxies the Wikidata class by `topic_id` until the D4a register carries it; recorded in the contract and to be amended in H10-corpus.md before pilot use.
- Bin labels (`1-512`, …) and the fixed D6a output budgets are derived provisionally in `run.bin_budgets`; the pilot manifest (milestone 4) pins them.
- Judge reasoning settings (off/low per judge) are live-adapter parameters and are not exercised offline.
- `--live` is structurally gated: provider stages need an approved manifest and an entry in `LIVE_ADAPTERS`; today every `--live` request exits 3 before any call.

## Pending (milestones 3+)

D5a scoring adapters (tokenizers, window/prefix matching, F1, cross-checks against `scripts/h9_public_scores.py` and `src/itersum/evaluation/gte.py`), D5b resampling, Bonferroni intervals and preference accuracy (milestone 3); `validate`/`freeze`/`test`/`export`/`verify` (milestone 4); the D4a register, the translator trial on ten QIDs, live adapters (Cascade vLLM, Z.AI, RouterAI, local GGUF) and the pilot itself.

## Status tracking

PLAN and the H10 status lines are updated in both languages with this milestone. If the register format changes while building the real D4a register, H10-corpus.md D4a is amended in both languages before the change is used.
