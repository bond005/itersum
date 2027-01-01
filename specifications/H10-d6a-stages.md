# H10-D6a. Run stages and providers: implementation contract (milestone 2)

[Русский](H10-d6a-stages_ru.md) · [Execution D5–D6](H10-execution.md) · [Data D2–D4](H10-corpus.md) · [Offline milestone 1](H10-d6a-offline.md) · [Scoring milestone 3](H10-d6a-scoring.md)

**Milestone contract.** Decomposition, module interfaces, edge cases and acceptance tests for the second H10-D6a step: the `run --stage` pipeline for `sources`, `split`, `generate`, `translate`, `compare`, `review` and `aggregate`, the injectable provider layer, the attempt/event logs and `--resume`. The semantic contract stays in [H10-execution.md](H10-execution.md) D6a and the table contracts in [H10-corpus.md](H10-corpus.md) D4a; this document records how the code is split and what the tests pin down. Milestone 2 remains offline: only fake providers are shipped, and `--live` stays blocked until an approved manifest passes `check`. The lead's decisions of 2027-01-01 are recorded in H10-execution: pilot budget ceiling 1,000 RUB, reviewer pool (lead and students) and provider assignments including the fourth generator `sber/gigachat-4` and the translator `thinkingmachines/inkling-2-mini` (open weights or domestic hosting preferred).

## Scope and boundaries

In scope: stage orchestration and dispatch, table writing with the D4a field contracts, the provider interface with fail-closed budgeting, retries, event and attempt logs with flush discipline, caching and resume, rights gates (`use_ok`/`send_ok`/`redistribute_ok`), blinding and masked rater copies.

Out of scope for this milestone: D5a scoring adapters (tokenizers, window/prefix matching, F1) and D5b resampling, intervals and preference accuracy (milestone 3); `validate`, `freeze`, `test`, `export`, `verify` (milestone 4); live provider adapters (vLLM on Cascade, Z.AI, RouterAI, local GGUF) — implemented in milestone 4, see the [live contract](H10-d6a-live.md); the pilot itself. Nothing here imports the `itersum` runtime (`core`, `scoring`) or assumes a summarization use case; the package stays standard-library-only with pyarrow loaded lazily, as in milestone 1.

## Modules

| File | Input → output | Acceptance |
|---|---|---|
| `providers.py` | Provider protocol: `generate`, `translate`, `judge` with token counting and request fingerprints → text, verdict or raised `BudgetError`/`ProviderError` | Every call reserves full rendered input plus maximum output against the manifest caps; zero-cap unapproved providers raise `BudgetError` before any call; fake providers are deterministic per seed and never touch the network; `--live` without both approval and an implemented live adapter fails closed |
| `logs.py` | Injectable clock, run root, stage → `events.jsonl`, `attempts.jsonl` | Events flush at stage start, each completed item, at least every 60 s while waiting, and at exit; attempts record request ID, key, attempt, finish reason, tokens and cost; no texts, secrets or hidden reasoning in logs; writes are atomic (temp file + rename) |
| `stages.py` | Manifest artifacts, run root, providers → `sources`, `split.jsonl`, `texts`, `pairs`, `comparisons`, `reviews`, `labels`, `exclusions` | Each stage validates the D4a field contracts, rejects unknown fields and duplicate keys, honors the rights gates, writes `ok`/`excluded`/`failed`/`pending` statuses with reasons, and is idempotent under `--resume` |
| `run.py` | `--manifest --stage <name> [--resume] [--live]` → exit code 0/2/3/4/5 | Default offline; stage name from the D6a table; `--resume` verifies hashes and skips only valid entries; unhandled exceptions exit 4 |

`stages.py` is the only large module; if it exceeds ~400 lines during implementation, split it into `stages_data.py` (`sources`, `split`) and `stages_items.py` (`generate`, `translate`, `compare`, `review`, `aggregate`) without changing the contracts.

## Provider interface

A provider declares `name`, `family`, `role` (`generator`/`translator`/`judge`), `revision` or API version ID, `context` and `output` caps, price, and the applicable tokenizer for pre-send counting. The stage counts the full rendered input (including framing specials) with that tokenizer before every call, per invariant I1 style: `input_tokens + max_output_tokens > context` blocks the call. The manifest budget supplies monetary, token, memory and latency caps; a provider entry without `approval` coverage has a zero cap. Reservations are reconciled from receipts; missing usage retains the reservation until resolved. Retry policy: 180 s timeout, 429 or 5xx → two retries after 5 s and 20 s honoring `Retry-After`; malformed or truncated output → one retry with doubled reserve if context and funds permit, else `failed`. Never cache invalid responses. Request fingerprints (model, revision, parameters, view, order, limits, input hash) are recorded in `attempts.jsonl`; cache keys cover the fingerprint. Fake providers return canned, seed-stable outputs and report zero cost; they exist for tests, smoke runs and stage development only.

## Stage contracts

All stages read the artifact paths from the manifest, work in the run root, and append to `exclusions` for every `excluded`/`failed`/`pending` outcome. Stage inputs and outputs use the D4a table formats; writers enforce the same required/optional field sets that `read_table` validates.

- `sources`: reads `register.jsonl` (format defined in H10-corpus D4a), verifies each `locator` exists, hashes raw bytes, applies normalization (CRLF/CR → LF, NFC, outer trim only) and emits `sources` with computed `raw_sha256` and `clean_sha256` and stable `source_id`. Rejects unknown fields, duplicate keys, non-boolean permissions, missing attribution or license, and any row whose `retrieved_utc` is not parseable. Rows with `use_ok=false` are excluded with reason; `send_ok=false` and `redistribute_ok=false` are carried forward but forbid the corresponding later operations. Two different locators with identical clean bytes are allowed (distinct IDs); identical locators with differing contents stop the stage.
- `split`: builds connected components from shared primary QIDs, documents, topics, revisions and exact hashes; for sources and references of at least 50 words merges components at five-gram Jaccard ≥ 0.85; assigns `u = int(SHA256(UTF8("42:" + group_id)), 16) mod 100` → 0–49 `development`, 50–69 `validation`, 70–99 `test`; `reserved` topics go to `test` with the flag; pilot groups stay `pilot`. Emits `split.jsonl(group_id, split, reserved, source_ids[])` and reports realized counts by language, task, length and domain. A QID spanning `development` and `test`, a missing reference or a repeated section ID is an integrity failure (exit 4). Quotas are filled in hash order from reserves within each split; shortfalls are documented, never repaired by changing the seed.
- `generate`: for each A task and core generator renders the system message and canonical user JSON `{instruction, evidence:[{id,text}]}` with ordinal numbers replacing document IDs. The reference, paraphrases and other answers are never exposed. One complete response per model and task at temperature 0.65, `top_p=0.95`, seed 42 where supported, reasoning off; output budgets by target bin (1,024/2,048/4,096/8,192/12,288). If shared evidence and reserve cannot fit, the cell is flagged unavailable before generation. Refusals and wrong-language answers are retained with flags; truncation follows the D6a retry rule. Emits candidate `texts` (role `candidate`, lengths per applicable tokenizer), `pairs` (`variant=core`, `origin` = generator family), and per-call attempts.
- `translate`: receives only the source edition as a JSON array `{id,text}`; the target edition is never exposed. Segments at section, then paragraph boundaries, one input segment up to 4,096 tokens, reserve 8,192, temperature 0. Rejects a single oversized paragraph. Verifies every ID appears exactly once in the output; a `translation_check` review records `pass` or defects in `reason`. Material errors get one retry with a defect list; a second failure excludes the QID from paired analysis. Both directions are repeated with the second translator on every tenth QID in hash order as sensitivity checks. Emits translation `texts`, `pairs` (`variant=translation`), `translation_check` reviews and attempts.
- `compare`: for C, per anchor selects three distinct pages (directly linked, same class without a direct link, different domain), checks candidate-to-anchor length ratios in [0.67, 1.5], replaces infeasible anchors before rating, and emits `comparisons` with `stratum=hard` for W5-vs-W5 and `easy` otherwise, in canonical pair ID order. Never samples by metric failures. Input `links.jsonl(qid, linked_qids[])` comes from the D3a link extraction; until the D4a register carries the Wikidata class, the same-class category is proxied by `topic_id` (recorded deviation, amended in H10-corpus.md before the pilot uses real classes).
- `review`: builds blinded items with masked generator identifiers (substitutions logged, originals preserved for scoring); masking that would change meaning flags compromised blinding. For A/B one user message `review + LF + ab + LF + views[i] + LF + JSON` per view (`review` is the shared preamble, `ab` the A/B rubric, both keyed by language; the preamble requests `coverage,support` for B), key order `reference,candidate` for views 0 and 2 and `candidate,reference` for view 1, separate conversation per view, both texts in full. For C `c + LF + JSON{anchor,left,right}` with swapped texts on the second call, two orders per judge. Requires JSON without surrounding prose: nonempty `reason`, integer `score`, plus integer `coverage,support` for B; Booleans and 11 are rejected. Emits `reviews` with `kind`, `view`, `order`, `status`, `request_id`.
- `aggregate`: per judge takes the median over views, divides by 10; `quality=(mistral+glm)/2` without rounding; B adds `coverage`/`support` medians to `facts`; C maps preferences back to canonical IDs, requires four identical decisions for consensus including a tie, and keeps `insufficient` as indeterminate. Fewer than all six A/B responses give no `quality` (status `failed` with reason, individual ratings preserved). Emits `labels` and updates `agreement.json` model-side (human side arrives with D4c). Never impute zero for missingness; `0` is a valid judgment.

Every stage writes `rows_in = rows_ok + rows_excluded + rows_failed + rows_pending` into its completion event. Pending items preclude stage completion.

## CLI and exit codes

```bash
python scripts/h10.py run --manifest runs/H10/pilot/manifest.json --stage sources --resume
python scripts/h10.py run --manifest runs/H10/pilot/manifest.json --stage split
```

`--stage` takes one stage from the D6a table. Default offline; `--live` requires an approved manifest covering the operation and, since milestone 4, a buildable live adapter ([live contract](H10-d6a-live.md)), otherwise exit 2/3 before any call. Exit codes: 0 success, 2 invalid inputs or permissions, 3 budget/external failure, 4 integrity failure, 5 no eligible choice. `--resume` verifies the manifest and input hashes, skips valid entries, recomputes the rest; changing inputs mid-run without a new manifest revision exits 4.

## Acceptance tests

Offline pytest tests under `tests/evaluation/h10/`, default markers, no network, no model weights, no `torch`/`transformers` imports; fake providers and an injectable clock stand in for live services.

| Test module | Pins down |
|---|---|
| `test_providers.py` | protocol shape; deterministic fakes; budget reservation and zero-cap rejection before any call; I1-style pre-send counting; retry policy including `Retry-After`, malformed-output single retry and `failed`; fingerprint and cache-key coverage; `--live` fail-closed |
| `test_logs.py` | event flush points (start, item, 60 s, exit) with a fake clock; attempt fields; no texts/secrets in logs; atomic rename |
| `test_stages_sources.py` | register validation, raw/clean hashing, normalization cases (CRLF, NFC, trim), permission gates, unknown fields, duplicate keys, stable `source_id`, exclusion reasons |
| `test_stages_split.py` | component building and Jaccard merge, `u`-hash assignment and proportions, reserved topics, pilot-forever, split immutability, integrity failures (spanning QID, missing reference, repeated section), quota filling without seed changes |
| `test_stages_generate.py` | prompt rendering without reference, ordinal ID replacement, pre-send budget check, cell-unavailable flags, refusal/wrong-language flags, pairs emission, resume idempotence |
| `test_stages_translate.py` | source-only exposure, section/paragraph segmentation, oversized-paragraph rejection, ID exactness, defect-list retry, second-failure exclusion, tenth-QID repeat, `translation_check` records |
| `test_stages_compare.py` | canonical pair order, strata, three comparisons per anchor, length-ratio bound, infeasible-anchor replacement |
| `test_stages_review.py` | blinding and substitution logs, view/order matrix, JSON-only parsing (Booleans, 11, prose rejected), per-view conversations, reviews emission |
| `test_stages_aggregate.py` | per-judge median /10, `quality` mean, five-of-six rule, C consensus and `insufficient`, B facts, `n_valid`, no zero imputation |
| `test_run.py` | stage dispatch and exit codes, offline default, `--live` gating, resume hash verification, event/attempt integration |

## Verification after implementation

Default pytest suite plus `-m 'not model'`, `ruff check`, strict `mypy` on the new files, line coverage of `src/itersum/evaluation/h10` reported separately (≥85% on the new modules), and a scoped mutatest2 sample per the project rules with a survivor analysis.

## Status tracking

`reports/H10-d6a-stages.md` and `reports/H10-d6a-stages_ru.md` record the TDD cycle, coverage and mutation results. PLAN and the H10 status lines are updated in both languages after the milestone passes. If the register format changes while building the real D4a register, H10-corpus.md D4a is amended in both languages before the change is used.
