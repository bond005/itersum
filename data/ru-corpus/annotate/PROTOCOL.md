# Legal document annotation: participant instructions

## What this work is

You read a legal document and write its **summary (reference)** — a few
paragraphs in your own words. These references become the gold standard for
evaluating automatic summarization systems: a system is judged good when its
summary is close to your reference. The honesty of that evaluation depends
directly on how carefully you write.

## Step by step

1. Open the task list: `TASKS_ru.md` in this folder. Find your documents.
2. Open the document text: `../legal/<code>.txt` (the code comes from the
   list, e.g. `fz-99-licenzirovanie`). Plain UTF-8 text.
3. Read the document. Read all of it, but you don't need to memorize
   details: the goal is to understand the subject, the main provisions and
   the key details.
4. Write the summary following the rules below.
5. Save it into the **already created** template file:
   `../annotations/<code>/a1.md` (first annotator) or `a2.md` (second).
   Nothing needs to be created or renamed.
6. Replace `______` in the template with your ID (initials or a name).

## Summary rules

- **Length**: at most **350 words** (about one page of text). Shorter is
  fine, longer is not. No token counting is needed — length is checked
  automatically.
- **Facts only**: the document's content. No judgments ("the document is
  good"), no commentary, no recommendations, no personal opinions.
- **Your own words**: a coherent paraphrase. Do not copy whole phrases from
  the source; paraphrase. Exact names, numbers, dates and terms (bodies,
  article numbers, thresholds) must stay exactly as in the source.
- **Structure**:
  1. first sentence — what the document is and what it is about;
  2. then — the main provisions and conclusions in order of importance;
  3. at the end — the most significant details (deadlines, thresholds,
     exceptions) if they matter.
- **Neutral style**: no "firstly", no "it is worth noting", no exclamation
  marks, no unnecessary officialese.

## Example (illustrative, not from the corpus)

Document:

> Plant director's order No. 14 of 03.03.2024 "On the procedure for issuing
> passes". Passes are issued at the pass office from 8:00 to 17:00 upon
> presenting a passport. One-day temporary passes are issued upon a request
> from a department head filed no later than 16:00 of the previous day.
> Losing a pass incurs a fine of 500 roubles. Warehouse workers receive
> passes around the clock through security.

Good summary:

> The plant director's order of 03.03.2024 No. 14 defines the procedure for
> issuing passes at the enterprise. Passes are issued at the pass office
> from 8:00 to 17:00 against a passport; a one-day temporary pass is issued
> upon a department head's request filed before 16:00 of the previous day.
> Losing a pass is fined 500 roubles. Warehouse workers receive passes
> around the clock through security.

Bad summary (don't do this): "The order seems reasonable and generally
useful. Firstly, it says how to get passes…" — judgments and markers are
forbidden.

## Roles

- **Annotators** (two per document): each writes their summary
  **independently**, without consulting the other annotator. The document
  may be discussed only at the adjudication stage.
- **Adjudicator** (one per document): reads the document and both
  summaries, then writes the final reference into `final.md` — keep one
  summary entirely, merge parts of both, or rewrite. No judgments; the
  350-word limit stays.

## FAQ

- **The document is very long.** That's normal: the summary is still short.
  Read section by section and note the essentials. Reading time estimates
  are in the task list.
- **A term is unclear.** Convey the meaning as you understand it; when in
  doubt, keep the term as-is. The adjudicator will check.
- **May I quote?** Short exact formulations (names, numbers, amounts) —
  yes, keep them. Whole paragraphs — no.
- **What to write as ID?** Any clear signature (initials, name,
  "annotator-1"). Just use the same ID in all your files.

## Where things are

- Task list and volumes: `TASKS_ru.md` (next to this file).
- The adjudicator instructions: `ARBITRATION.md`.
- Document texts: `../legal/<code>.txt`.
- Your files: `../annotations/<code>/a1.md`, `a2.md`, `final.md`.
- Leave everything else in `legal/` and `annotations/` untouched.
