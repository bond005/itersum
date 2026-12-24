# Reference adjudication: instructions for the adjudicator

## What this work is

Two annotators have independently written a summary each for the same
legal document (`a1.md` and `a2.md`). Your job is to merge them into **one
final reference**: the summary that will count as the "correct answer"
when automatic summarization systems are evaluated. Your word is final.

## Step by step

1. Open the document list: `TASKS_ru.md` in this folder.
2. For each assigned document, open three files:
   - the document text: `../legal/<code>.txt`;
   - the drafts: `../annotations/<code>/a1.md` and `a2.md`.
3. Read the document (all of it, carefully — you answer for accuracy) and
   both drafts.
4. Write the final reference into the **already created** file
   `../annotations/<code>/final.md`. Nothing needs to be created.
5. Replace `______` in the template with your ID (e.g. your initials).
   The annotator IDs (`a1`, `a2`) are recorded into the bookkeeping
   separately — nothing else is required from you.

## Final reference rules

- **Length**: at most **350 words** (about one page). Shorter is fine,
  longer is not.
- **Facts only**: the document's content. No judgments, no commentary on
  the drafts, no recommendations.
- **Your own words**: a coherent text; exact names, numbers, dates and
  terms stay exactly as in the source.
- **Structure**: first sentence — what the document is and what it is
  about; then — the main provisions in order of importance; at the end —
  key details (deadlines, thresholds, exceptions) if they matter.

## How to merge two drafts

- If the drafts **agree in substance** — take the more complete and
  coherent one, polish lightly if needed.
- If they **disagree on facts** (numbers, deadlines, conditions) — check
  the document text and keep in the final what the source actually says.
- If one draft contains a **factual error** — the final must not; fix it
  silently with the correct text.
- If they **differ in style** — pick the more coherent and neutral one.
- Merging parts of both drafts is allowed; adding anything the document
  does not contain is not.

## FAQ

- **Drafts too long?** Your final is still capped at 350 words — cut
  secondary details.
- **Drafts clearly too short?** You may add only what is really in the
  document and matters for understanding.
- **What ID to write?** Any clear signature; just use the same ID in all
  your `final.md` files.
- **Should I edit a1.md / a2.md?** No — leave the drafts untouched; only
  `final.md`.

## Where things are

- Document list and volumes: `TASKS_ru.md` (next to this file).
- The summary rules (for context): `PROTOCOL.md`.
- Document texts: `../legal/<code>.txt`.
- Your files: `../annotations/<code>/final.md`.
