# D1: Candidate generation and pre-scoring rejection

[Русский](D1-candidates_ru.md) · PLAN row D1 · Spec v1.4: §5.2 step 5, §7.4, table 8

Goal: replace the single candidate per chunk with N candidates (`core/selector.py`): leaf chunks use `n_candidates` (default 3), the final fold uses `n_candidates_final` (default 5); temperatures cycle over `sampling_temperatures`. Before scoring (D4), candidates with obvious defects are rejected: empty text, the last sentence repeated ≥ 3 times in a row, or a response of exactly `max_completion_tokens` tokens (truncation). If every candidate is rejected, one recovery attempt runs (N=1, temperature 0.2); if that also fails, `AllCandidatesRejectedError` is raised.

## Dependencies

- B3 (client), C2/C4 (`process_level`, the network-retry contract), B1 (`AllCandidatesRejectedError`).
- D4 (later) replaces "first non-rejected candidate wins" with composite scoring (I4: tie → lower temperature index).

## Data model and decisions (D1-D1)

```python
def reject_candidate(text: str, max_completion_tokens: int, counter) -> str | None
    # reasons: "empty" | "truncated" | "repeated-final-sentence" | None

@dataclass(frozen=True)
class CandidateResult:
    text: str                        # the chosen candidate
    retried: bool                    # chosen from the recovery attempt
    completions: tuple[Completion, ...]  # every successful response (rejected included)
    rejected: tuple[str, ...]        # reasons of the discarded candidates
    warnings: tuple[str, ...]        # accepted-with-warning notices (final fold, E6-D1)
```

- Rejection order: empty → truncation → final-sentence repetition. The repetition check normalizes whitespace and counts the trailing run of identical sentences via `split_sentences`; a run of 3 or more rejects. Truncation is `counter(text) == max_completion_tokens` (counter-based, no dependence on the server's usage field).
- **Final-fold exception (E6-D1).** `select(..., final=True)` — used by the final fold — does not treat a completion of exactly `max_completion_tokens` tokens as a rejection: the task budget is a hard cap (lm-eval `max_gen_toks`, 512/1200/128 per §9.1), and a summary reaching it is accepted with a warning `"final summary reached the completion limit (N tokens); the output may be truncated"` recorded in `CandidateResult.warnings`. Intermediate fold candidates keep the truncation rejection — a truncated intermediate summary loses content. Decided 2026-12-24: on the EN ladder, cap-hit rejection emptied 35% of longbench_gov_report, violating the E9 "reject ≤ 5%" acceptance.
- The winner for now is the **first non-rejected candidate in temperature order**; generation is **lazy** — it stops at the first valid candidate (D4 replaces this with scoring, which requires generating all N). The temperature cycling is therefore observable through rejected candidates.
- Every successful response (chosen or rejected) contributes to `LevelUsage`; network-failed attempts contribute nothing.
- `CandidateSelector.select(messages, temperatures)` keeps the C4 network-retry per attempt (one retry at temperature 0.2). The rejection recovery is separate: after all N candidates were rejected, one more candidate is generated at 0.2; `AllCandidatesRejectedError` lists the reasons when it fails too.
- The `n_candidates > 1` `NotImplementedError` checks are removed from `summarize` and `process_level`.

## Testable examples

1. Cyclic temperatures: `n_candidates=5`, `sampling_temperatures=(0.3, 0.7)`, first two candidates rejected, the third valid → the captured request temperatures are `(0.3, 0.7, 0.3)` (cycling through rejected candidates); the winner is the third; 3 completions count in the usage.
2. Empty candidate: the first candidate is `""` → rejected with reason `empty`; the next valid candidate wins.
3. Repetition boundary: `"Итог. Итог."` is accepted; `"Итог. Итог. Итог."` is rejected (`repeated-final-sentence`); a trailing run of 3 after other sentences is also rejected.
4. Exact completion limit: a candidate text of exactly `max_completion_tokens` tokens is rejected (`truncated`); one token less is accepted.
5. Exhaustion: all N candidates and the recovery candidate are defective → `AllCandidatesRejectedError` with the reasons.
6. Recovery after rejection: N rejected candidates, then a valid one at temperature 0.2 → chosen with `retried=True`; the captured temperatures end with `0.2`.
7. Engine level: `process_level` with `n_candidates=3`, 2 chunks, the first candidate of each chunk rejected → 4 requests in total, summaries come from the chosen candidates, captured temperatures cycle `(0.3, 0.7)` per chunk.
8. Final fold: `select(..., final=True)` with a candidate of exactly `max_completion_tokens` tokens → accepted, the result carries the truncation warning; the same candidate with `final=False` → rejected.
8. Final fold: the single-step path with `n_candidates_final=3` and a rejected first candidate sends 2 requests for the final fold.
9. N=1 still rejects: a single empty candidate falls back to the 0.2 recovery (the C4 network-retry behavior is unchanged for N=1).

## Acceptance (PLAN D1)

Test 2/3 final sentence repetitions, exact completion limit and `AllCandidatesRejectedError` after retry exhaustion.
