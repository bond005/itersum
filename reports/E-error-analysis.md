# E9-D5: error analysis of the controlled evaluation

[Русский](E-error-analysis_ru.md) · [Statistics](E9-statistics.md) · [Thresholds](thresholds/E9-thresholds.md)

Selected cases from the 2026-12-30/31 controlled runs; the goal is to show where the hierarchy gains, where it loses and what the losses look like, not to relabel the verdicts.

## 1. Where the hierarchy wins

### EN books (InfiniteBench, 103 books)

- BERTScore: mean +0.0086 over the whole R > 1 population; on the books alone the per-book median is positive and 79 of 112 primary pairs win.
- ROUGE deltas are strongly positive (mean ROUGE-1 +0.075, ROUGE-2 +0.019): the hierarchy brings back content words the truncated head never sees — characters, events and endings spread across the book.
- 18 books sit in the `extremely-long` group (R > 16) and still produce coherent plot-level summaries — the multi-level fold stack terminates and covers the tail (I3 holds).

### RU fiction (30 novels)

- BERTScore mean +0.0080 over the RU primary population; ROUGE-1 +0.046, ROUGE-L +0.009.
- The plot pack (E7-D3) works as designed: both arms retell the storyline, and the hierarchy sees events beyond the head (7–9 of 10 works in the December sample were positive; the full 30-work run keeps the effect).

## 2. Where the hierarchy loses or stays flat

### Mid-length documents (1 < R ≤ 2)

- EN GovReport (20) and QMSum (15) deltas are around zero or slightly negative: a truncated head already covers most of a 15–20k-token report, and the fold overhead (markers, re-summarization) does not pay for itself.
- RU legal documents behave the same way (11 of 20 positive in December; the mean stays within noise). Abstractive legal references penalize both arms equally.

### Multihop QA (E10)

- At the 16k window the hierarchy slightly *hurts* EN QA: prefix F1 0.266 vs hierarchy 0.239. Folding documents that nearly fit the window drops the question-relevant evidence before the final answer step.
- At the 4k window the hierarchy loses most of the multihop evidence (EN prefix 0.194 vs hierarchy 0.060; RU prefix 0.373 vs hierarchy 0.337). The leaf instruction "extract facts relevant to the question" squeezes the evidence through the window twice and the linking facts do not survive.
- The `Recovery` ratio (E10-D1) is therefore not computable on any window: the denominator (full − prefix) is positive, but the numerator is negative — the hierarchy does not yet recover what truncation loses. This is the main algorithmic finding of stage E.

## 3. Typical error shapes

- **Lost endings.** On books, the largest per-ID losses come from final chapters (names and resolutions introduced late in the text); the fold chain preserves the beginning better than the end.
- **Reference mismatch.** Plot references from Wikipedia «Сюжет» sections include framing sentences the summaries omit; this hits ROUGE more than BERTScore.
- **Aggressive folding.** At 4k/2k windows the leaf summaries drop names, dates and numbers — exactly the tokens multihop QA needs (recorded verbatim in E10 examples: "The provided text does not contain information about…").
- **Forced final folds.** 0/1692 EN and 0/724 RU candidates were rejected; stagnation warnings are rare in the logs (the 0.95 compression threshold holds at N=1).

## 4. Cost

- EN: baseline 202 requests / 2.1 M input tokens; hierarchy 1 589 requests / 21.0 M input tokens — 10× input tokens for the primary population, concentrated in the 85 `very-long` and 18 `extremely-long` books.
- RU: baseline 89 / 0.88 M; hierarchy 375 / 8.4 M input tokens — 9.5×.
- Rejection: 0% on both languages (0/1692 EN, 0/724 RU); no recovery generations were triggered.

## 5. Interpretation for the release

The hierarchy provides a measurable, positive effect on long narrative documents (books, novels) with a large token premium, parity on mid-length reports, and no benefit — currently a clear loss — for multihop QA under the tested prompts. These conclusions shape the G1 hypotheses: leaf prompts that preserve candidate facts (rather than compress them to the window) and a QA-specific fold policy are the first things to try before re-running E10.
