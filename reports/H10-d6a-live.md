# H10-D6a. Live providers, final stages and pilot tooling: implementation report (milestone 4)

[Русский](H10-d6a-live_ru.md) · [Milestone contract](../specifications/H10-d6a-live.md) · [Execution spec](../specifications/H10-execution.md) · [Offline milestone 1](H10-d6a-offline.md) · [Stages milestone 2](H10-d6a-stages.md) · [Scoring milestone 3](H10-d6a-scoring.md)

**Milestone 4 of H10.** Live provider adapters (Z.AI `glm-5.3-flash`, Cascade vLLM, RouterAI, local GGUF llama-server), chat-template rendering with real token counting replacing the `chars` placeholder in `generate`/`translate`, the remaining stages `validate`, `freeze`, `test` (with the D5b contrasts, Bonferroni intervals and preference accuracy wired into `results.json`), `export` and `verify`, the ten-QID translator `trial`, and the D4a register builders are implemented under TDD and verified offline. Real tokenizers are exercised by 14 new `model`-marked tests on the local offline HF cache; live service calls remain pilot operations executed by the lead with credentials, never in CI. The D4a register content, the translator trial on live endpoints and the pilot itself are the operational remainder.

## TDD cycle

1. Red: collection errors for `test_templates`, `test_live`, `test_stages_final`, `test_stages_release`, `test_trial`, `test_register` and the `run`/CLI extensions — the modules did not exist.
2. Green: minimal implementations of `templates`, `live`, `stages_final`, `stages_release`, `trial`, `register`, the provider-protocol amendment (`system`/`user` messages, per-provider counters, `CallFingerprint.template_sha256`) and the `run` dispatch; the suite turned green stage by stage.
3. Defects found by the tests themselves and fixed along the way:
   - `safe_token_ids` needs `tokenizer.encode`; the fake chat tokenizer only had `tokenize` — `encode` added to the test helper.
   - `ok_body(usage=None)` could not express “usage absent” — the helper now strips the key explicitly.
   - `seed_supported` was excluded from the forwarding whitelist by construction; `LiveProvider` now carries it as a separate flag instead of smuggling it through `extra`.
   - validate’s kappa on systematically offset reader ratings produced −3 (correct QWK behaviour); the scene was rebuilt with agreeing readers, and the gate now reports `below_threshold` with a reason instead of failing silently.
   - the freeze digest originally bound the labels/pairs/tasks content — wrong: test labels legally appear only after freeze, and the tables keep growing. Freeze now binds selections, the split map and the manifest (code/settings) only, while the test-label guard remains.
   - the distribution-shift report joined labels through validation pairs only, so development labels were invisible; it now joins through all pairs.
   - the first test scene used perfectly linear F1 columns (all r = 1, degenerate draws) and one pair per task (no within-task preference comparisons); the scene now has four groups with two pairs each and noisy legacy/window/prefix columns.
   - in the trial, two translators producing identical text share one `text_id`, and the `translation_check` review collapsed onto one family; acceptance now counts every matching pair and deduplicates by review id.
   - `run_translate` writes duplicate `translation_check` rows for identical translations; the trial deduplicates them by `review_id`.
   - the mutatest2 disposable venv gained pandas, pyarrow and PyYAML (recorded per the project rules), and the test command pins the venv python because the PATH `python` collects tests with a different interpreter.

## Implemented

- `templates.py` — `ChatRenderer` (render, `count_chat`, `count_text`, `verify_template`), `load_provider_tokenizer` (pinned revision, `trust_remote_code=False`), `build_renderer` with a template artifact and hash verification (mismatch → `IntegrityError`).
- `live.py` — `LiveProvider` implementing the amended protocol (payload from fingerprint parameters, `max_tokens` from `fingerprint.limits[1]`, `seed` only with `seed_supported`, whitelisted manifest extras), `UrllibTransport` (180 s timeout, 429/5xx/timeout → `TransientFailure` with `Retry-After`, other HTTP errors → `BudgetError` without body echo), `build_live_provider` for `zai`/`cascade_vllm`/`routerai`/`llama_server` (credentials from environment only, base URLs from environment or pinned defaults).
- `providers.py` — `CallFingerprint.template_sha256`; `FakeProvider` switched to `system`/`user` keywords with `count_chat`/`count_text`/`lengths_key` (`chars`), keeping the joined string in `inputs`.
- `stages.py` — `generate`/`translate`/`review` count with the provider’s own counters (I1-style pre-send check) and key `texts.lengths` by model id for live runs; translation segmentation uses the primary translator’s counters; `llama_server` added to `LOCAL_PROVIDERS`; the `chars` `tokenizer_for` placeholder removed.
- `stages_final.py` — `quadratic_weighted_kappa`; `run_validate` (reader kappa ≥ 0.60, Spearman quality↔human ≥ 0.70, C decisive agreement/share gates, distribution-shift/missingness/disagreement/cost reports, exit 4 on failed gates with `validation.json` written); `run_freeze` (HMAC-SHA256 custodian signature, `H10_CUSTODIAN_KEY_FILE`, test labels rejected at freeze); `run_test` (signature verified before any test read, frozen winners and fixed D5a layers, H1–H3 contrasts with whole-component resampling — Bonferroni 0.625/99.375 for H1/H2, exploratory 2.5/97.5 otherwise, >1% undefined rule — H5 for short bins, H4 B→A transfer, D5b.4 preference accuracy, D5b.5 controls, `results.json`).
- `stages_release.py` — `run_export` (D6c projections, salted deterministic reviewer pseudonyms, `redistribute_ok` suppression, license/attribution lines, EN/RU cards, `release.yaml`, per-file hashes, reconciliation counts, frozen selection); `run_verify` (hash verification, YAML without warnings, model-free selection replay within 1e−10, `rows_in = ok + excluded + failed + pending`, F1 sample under D5a with `--live` or `skipped`).
- `trial.py` — `run_trial`: both pinned translators over ten QIDs in both directions via `translate` with `every_nth=1`, per-family acceptance from `translation_check` reviews, ≥ 18/20 before correction, recommendation by success count → cost → ID, `NoEligibleChoiceError` (exit 5) when nobody qualifies.
- `register.py` + `scripts/h10_register.py` — MTRAG `reference.jsonl` extraction (ANSWERABLE, single target, nonempty evidence, instruction from the last turn), deny-by-default permissions, rows verified against the real `sources` stage.
- `run.py`/`scripts/h10.py` — `STAGE_NAMES` extended to 14 stages; `--live` builds adapters from the manifest; dispatch for `trial` (requires `--live`), `validate`/`freeze`/`test`/`export` (no live operations), `verify` (`--live` for the F1 sample).
- Tests: 619 offline tests under `tests/evaluation/h10/` (no network, no weights, no `torch`/`transformers` imports) plus 50 model tests (`test_d5a_models.py`, `test_live_models.py`).

## Quality gates

- Scoped offline suite `tests/evaluation/h10`: 619 passed. Default project suite plus `-m 'not model'`: 1,195 passed, 63 deselected. Model suite on the local machine with `HF_HUB_OFFLINE=1`: 50 passed (~28 s; tokenizers only, no GPU needed).
- `ruff check` on the h10 package, its tests, `scripts/h10.py`, `scripts/h10_register.py` and `windows.py`: clean. Strict `mypy` (`MYPYPATH=src mypy src/itersum/evaluation/h10 src/itersum/evaluation/windows.py scripts/h10.py scripts/h10_register.py`): clean (27 files).
- Line coverage of `src/itersum/evaluation/h10`: **91% lines, 89% branches** offline-only. New modules: `live` 94%, `register` 93%, `templates` 92%, `stages_release` 91%, `trial` 90%, `stages_final` 87%. Command as in milestone 3 with the same `h10.coveragerc`.
- Model acceptance: real provider tokenizers render and count on the offline HF cache — `zai-org/GLM-5.3-Flash`, the Qwen3 family (`Qwen/Qwen3-4B-Instruct-2507` stand-in; the exact 8B/3.8-27B revisions are pinned in the pilot manifest), `bond005/meno-lite-0.1`, `google/gemma-4-E4B-it`; `count_text` matches `encode(..., add_special_tokens=True)`, the template source verifies against its own hash, and `count_chat` equals a manual `apply_chat_template(tokenize=True)`.

## Mutation testing

mutatest2 4.0.1 in the disposable `/tmp/opencode/mutest2-venv` (Python 3.12.3; pandas, pyarrow and PyYAML added for the new imports). Control mutation (`a + b` → detected) passed. Sample: 25 locations from 3,127 potentials (0.80%), seed `20270101`, serial dispatch, `pytest -q tests/evaluation/h10` with `PYTHONPATH=src` and `PYTHONPYCACHEPREFIX` isolation; the test command pins the venv python (the PATH `python` is a different interpreter).

Final run: **51 trials, 41 DETECTED, 10 SURVIVED**, no errors or timeouts. Ten gaps were found and closed with distinguishing tests, each confirmed DETECTED on a rerun or by direct bytecode mutation:

- `register.py:135` (`len(targets) != 1` → `<`): two-target rows must be skipped — `test_mtrag_two_targets_skipped`;
- `stages.py:338` (unknown reference source): the reference-validation block in `run_split` runs only when `texts` is passed and was untested — `test_split_with_texts_*` (three tests);
- `stages.py:1793` (score bounds): `0` and `10` are valid judgments — `test_score_zero_accepted_as_boundary`/`test_score_ten_accepted_as_boundary`;
- `stages.py:1996/1998` (role checks): wrong reference/candidate roles must fail the pair with roles chosen on both sides of the lexicographic boundary — `test_reference_with_wrong_role_fails_pair`/`test_candidate_with_wrong_role_fails_pair`;
- `stages_final.py:244` (human-only kappa): model reviews must not enter reader kappa — `test_validate_kappa_uses_only_human_reviews`;
- `stages_final.py:279` (kappa threshold): a panel with kappa exactly 0.60 must pass the ≥ 0.60 gate — `test_validate_kappa_exactly_at_threshold_passes`;
- `stages_release.py:423` (replay failure): tampering with the released selection `r` must fail verification without hash masking — `test_verify_replay_failure_detected`.

Three of the final survivors (`stages.py:1793`, `stages.py:1996`, `stages_final.py:279`) were verified by writing the mutant bytecode directly and rerunning the distinguishing tests: the tests fail on the mutant and pass on the original (a pyc-loading quirk of the disposable environment, as with `selection.py:95` in milestone 3). The remaining seven survivors are proven equivalents:

1. `live.py:154` (`str | None` annotation `|` → `&`): annotations are not evaluated under `from __future__ import annotations`.
2. `live.py:238` (`None` → `False` for the output of an `ok=False` result): stages never consume the output of failed results.
3. `run.py:120` (`| None` → `| False`): annotation-only, as above.
4. `run.py:246` (`|` → `&` in the factory annotation): annotation-only, as above.
5. `stages.py:2053` (`ensure_ascii=False` → `True`): the payload is consumed as JSON; escaping round-trips to the same data.
6. `stages_final.py:1151` (`| None` → `| True`): annotation-only, as above.
7. `trial.py:95` (`variant == "translation"` → `>=`): the D4a variant enum (`core/transfer/translation/related/distant`) sorts at or below `translation`, so the comparison behaves identically on the admissible domain.

Sensitivity **41 / (41 + 0) = 100%** among tool-detected trials; raw report kept in the reports folder as `mutatest2-h10m4.rst`.

## Deviations and environment notes

- RouterAI speaks OpenAI Chat Completions at `https://routerai.ru/api/v1` (confirmed against the local OpenCode provider configuration); the per-call provider pinning and the recorded quantization are supplied by the lead per D6a §Pilot.1 and sent only from the manifest `decoding` whitelist.
- The Qwen3 model tests use the cached `Qwen/Qwen3-4B-Instruct-2507` tokenizer as the family stand-in; the exact `Qwen/Qwen3-8B` and `Qwen3.8-27B` revisions and the cluster chat template are pinned in the pilot manifest and verified by the smoke probe.
- `verify --live` means the local D5a encoders on the offline HF cache (like `score --live`); without it the F1 sample is recorded `skipped`. `validate`/`freeze`/`test`/`export` have no live operations and reject `--live` with exit 2; `trial` requires `--live`.
- The mutatest2 pyc quirk is recorded per the project mutation rules (three survivors detected by direct bytecode mutation).
- The stage/trial/register code was built and verified fully offline; live endpoint calls, the D4a register content and the pilot runs are lead-executed operations with credentials and reviewers, per the pilot runbook in the contract.

## Pending (operations after milestone 4)

Curating the real D4a register (MTRAG/Wikipedia/expert tasks) and approving its permissions; smoke examples per role on live endpoints (rendering probe vs server echoes); the translator trial on live services and freezing the pilot manifest revision; the pilot runs with the D6a gates (`check` → … → `verify`); D4c human ratings; the main run with its own budget decision; and the actual publication release by the owner.

## Status tracking

PLAN and the H10 status lines are updated in both languages with this milestone; the milestone 2 out-of-scope note (live adapters, `--live` gating) and the milestone 3 `chars` deviation are amended accordingly. The register format used by the builders matches H10-corpus D4a; if it changes while curating the real register, H10-corpus.md D4a is amended in both languages before the change is used.
