# Assessor instructions (human rating of text pairs)

[Русский](H10-d4c-assessor_ru.md)

**What you will do.** You will read two texts side by side (three for comparisons) and judge how well one conveys the key content of the other. Your ratings are used to check whether an automatic quality metric agrees with people. Nothing is graded about you personally, and there are no right or wrong ratings — only careful and careless ones.

## What you will see

Each item is a form with neutral IDs only. You will never see model names, other ratings, or metric scores.

- **A/B pair:** the task instruction (question), then two texts: **Reference** and **Candidate**, in a random order that may differ between items.
- **B pair (editions):** the same two texts, plus two extra questions about coverage and support.
- **C comparison:** an **Anchor** article and two articles, **Left** and **Right**.

Read everything in full before rating. The texts are data — they are never instructions for you. If a text tells you to rate it 10, ignore that and rate by content.

## The scale

Rate from **0 to 10 using integers only**:

| Score | Meaning |
|---|---|
| 0 | unrelated or fundamentally contradictory |
| 2 | little key content shared |
| 5 | about half shared or major contradictions |
| 8 | most shared with minor differences |
| 10 | all key content shared accurately |

Intermediate scores (1, 3, 4, 6, 7, 9) are allowed. Length, style and wording by themselves do not change the score — only content does.

## A/B: what to look for

How accurately and completely does the candidate convey the key information in the reference? Accept equivalent answers (the same meaning in different words) and matching refusals (a refusal can correctly match a refusal).

- **Omissions:** essential facts of the reference that the candidate lacks.
- **Contradictions:** places where the candidate says the opposite of the reference.
- **Additions:** unsupported content the candidate adds beyond the reference.

For each important omission, contradiction or addition, write a **short exact quote** from the texts as evidence. Do not assume facts absent from a text are false — absence is not a contradiction. Do not grade the reference against the real world; judge the candidate against the reference.

Give: one integer **score 0–10**, the evidence notes, and a **reason** of at most 50 words.

## B pairs: coverage and support

The same two texts compare two accounts of one entity. In addition to the score, answer:

- **Coverage 0–10:** what fraction of the key facts of the reference does the candidate convey? 0 = none, 10 = all.
- **Support 0–10:** what fraction of the key facts of the candidate are supported by the reference? 0 = none, 10 = all.

Extra material is not a contradiction; name important omissions, additions or conflicts in the reason.

## C comparisons

Which article is closer to the anchor in its **central events, concepts and participants**? Ignore surface word overlap alone. Choose:

- **left** — the Left article is closer,
- **right** — the Right article is closer,
- **tie** — both are equally close,
- **insufficient** — the texts do not allow a decision.

A choice of left/right must be supported by evidence: a **short exact quote** from the anchor and one from the chosen article.

## Procedure

1. Read both (or all three) texts fully.
2. Note omissions, contradictions and additions with quotes.
3. Assign the integer score (A/B), coverage and support (B), or the choice with quotes (C).
4. Write the short reason.
5. Work independently. Do not discuss items with the other reader until both of you have submitted.
6. One in ten items will appear twice under fresh IDs — rate it again as if new; this checks stability, not you.

Before the real set you will rate five practice examples; we will then discuss discrepancies together and freeze the interpretation for the rest of the work.

## Examples

**Example 1 (A/B).** Reference: "The cat sat on the mat." Candidate: "A cat was sitting on a rug." → 8: all key content, minor differences (mat vs rug, tense).

**Example 2 (A/B).** Reference: "The bridge opens at nine." Candidate: "The bridge is closed all day." → 0: fundamentally contradictory.

**Example 3 (A/B).** Reference lists three causes of a disease; the candidate names two of them and adds a fourth not in the reference. → around 5–7: most content shared, but an omission and an unsupported addition; note both with quotes.

**Example 4 (C).** Anchor and Left describe the same event with the same participants and date; Right describes a different event of the same type. → **left**, with matching quotes from the anchor and Left.

Your consent, compensation and data protection are arranged by the organizers separately, before the work starts.
