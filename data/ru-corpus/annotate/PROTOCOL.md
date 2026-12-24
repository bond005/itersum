# RU corpus annotation protocol (E7)

Spec: `specifications/E7-ru-corpus.md` (E7-D1 decisions). Goal: gold
references for summarization evaluation — **20 legal documents**, two
independent annotator drafts and one final adjudicated reference each.

## Annotator rules

1. **Length**: ≤ 500 tokens (~250–350 words, about half a page). Shorter is
   fine, longer is not.
2. **Facts only**: the document's content, no evaluation ("the document is
   good"), no meta-commentary, no recommendations.
3. **Style**: coherent abstractive Russian text, no bullet markers
   ("Firstly…"), no copying of whole source phrases (paraphrase). Names,
   numbers and dates exactly as in the source.
4. **Structure**: what the document is and its subject first; the main
   provisions/conclusions in order of importance; the most significant
   details (thresholds, deadlines, exceptions) last if they matter.
5. **No peeking**: annotators work independently; discussion happens only
   at the adjudication stage.

## Adjudicator rules

- Read the document and both drafts, then write `final.md` — the final
  reference.
- Allowed: keep one draft entirely (if the other is not better), merge parts,
  rewrite. Not allowed: exceeding 500 tokens, adding evaluations.
- Record both annotator IDs and the adjudicator name in `manifest.json`.

## File layout

- Drafts: `data/ru-corpus/annotations/<doc_id>/a1.md`, `a2.md`.
- Final reference: `data/ru-corpus/annotations/<doc_id>/final.md`.
- Provenance is already recorded in `data/ru-corpus/legal/README.md`
  (URL, retrieval date, kind, art. 1259 of the Civil Code).

## Completeness check

The `load_ru_manifest` loader (tests in `tests/evaluation/test_ru_corpus.py`)
requires: exactly 20 documents, 2 annotator IDs + an adjudicator each,
`source_url` and `rights_note` everywhere, tokens within [20k, 80k]. The
manifest fails validation until the annotations are recorded — that failure
is the readiness marker of the corpus.

## Draft template (a1.md / a2.md)

```markdown
# <doc_id>: <short document title>

<Coherent abstractive summary, ≤ 500 tokens, facts only.>
```
