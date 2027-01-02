# Curation instructions (selection of article pairs)

[Русский](H10-d3a-curation_ru.md)

**What you will do.** From a prepared list of candidates you will select 100 pairs of encyclopedia articles — a Russian article and an English article about the same entity — and for each pair record the domain, verify the identity of the entity, and mark how the two editions relate. Your selection is the material for comparing editions; nothing is graded about you.

## What you have

A table with one row per candidate pair and these columns:

| Column | Meaning |
|---|---|
| `qid` | Wikidata ID of the entity (the pair key) |
| `ru_title` / `en_title` | article titles in the two languages |
| `ru_words` / `en_words` | word counts (for `d`) |
| `d` | log of the length ratio: 0 = equal lengths; ±0.41 ≈ 1.5× difference |
| `title_similarity` | 0–1: how close the titles are (1 = identical) |
| `number_overlap` | share of common numbers/dates, 0–1 |
| `ru_paragraphs` / `en_paragraphs` | paragraph counts |
| `comparable_length` | whether the lengths are comparable (`|d| ≤ 0.405`) |

## Your task

1. **Select 100 QIDs**: 20 per domain — history, geography, natural sciences, technology, culture. Assign each selected pair one primary domain and a narrower topic (a few words). If a domain falls short of 20, do not pad it with off-topic pairs — record the shortfall instead.
2. **Verify the identity.** For every selected QID open both articles and confirm they describe the same entity (not homonyms). When in doubt — reject and pick another candidate.
3. **Mark the relation** of the two editions (use edit history, translation notices and the structure of the articles):
   - `independent` — the editions were clearly written independently;
   - `plausible_translation` — one edition appears to be translated from the other (or both from a third);
   - `unknown` — cannot be determined.
   Only `independent` pairs support the primary inference about independent editions; independence can never be guaranteed, so mark conservatively.
4. **Compare key event dates** between the editions (birth/death, founding, major events). Write `dates_ok` or list the mismatches in the notes.
5. **Record** everything in the provided form; leave rejected candidates blank or mark `no`.

Work with the full texts when checking identity and dates, not just the titles.

## Form

`runs/H10/data/wiki-curation.tsv` — the same candidate table plus empty columns to fill: `keep`, `domain`, `topic`, `independence`, `dates_notes`. Fill in the rows you select; leave the rest untouched.

## Examples

- `Q47670` Black Sabbath / Black Sabbath: identical titles, same band → likely `keep`, domain culture (music); check the edit histories — if the English article is a translation of the Russian one, mark `plausible_translation`.
- Two QIDs whose articles turn out to be about different people with the same name → `no`.
- A pair with identical titles but one article is a one-paragraph stub → reject; the editions must be substantive.

Your consent, compensation and data protection are arranged by the organizers separately.
