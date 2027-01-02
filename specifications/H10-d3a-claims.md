# Claims extraction instructions (central claims of one article edition)

[Русский](H10-d3a-claims_ru.md)

**What you will do.** For each article of the selected pairs you will write 5–10 short factual statements — the central claims of that edition — each tied to the section where it is stated. These claims are later checked against the other language edition; they are the material of the comparison, and nothing is graded about you.

## The task

Work through the 100 selected article pairs (200 articles: 100 Russian, 100 English). For **each article** write:

- **at least 5 and at most 10 claims**, and
- for each claim: the **section ID** where it is stated in that article.

A claim is a **central, verifiable factual statement** about the entity:

- events with dates, participants and places («opened in 1884», «died in Paris in 1900»);
- numbers and measurements («area 65,300 km²», «4,000 employees»);
- names, properties, relations («son of…», «part of…»);
- negations and limitations where they matter («never won the award»).

Choose the facts a reader would expect to find in ANY edition about this entity — not details only this article knows, not section titles, not opinions or editorial comments. Claims must be checkable against another edition of the same entity: prefer claims with dates, numbers or proper names, since those are compared explicitly.

## How to work

1. Open the article text (the prepared files in `runs/H10/data/wiki-extracted/{ru,en}/`; the list of pairs and titles is in `runs/H10/data/wiki-curated.jsonl`).
2. Read the whole article.
3. Write the claims as short declarative sentences in the language of the article (Russian claims in Russian, English claims in English).
4. For each claim record the section ID: Russian articles have sections `s1`, `s2`, … with titles; English articles have a single section `s1` — use it (optionally add the paragraph number, e.g. `s1 ¶4`).
5. Stop at 10 claims even if the article is rich — pick the most central ones; if fewer than 5 meaningful claims exist, note it in the `notes` column (do not invent claims).

## The form

`runs/H10/data/wiki-claims.tsv` — one row per claim, pre-filled columns per article: `qid`, `language`, `title`. Fill in: `section_id`, `claim` (and `notes` when needed). Add rows if you need more than the pre-filled five per article; leave unused rows empty.

## Examples

Article «BeOS» (EN), sections `s1` only:

| section_id | claim |
|---|---|
| s1 | BeOS was an operating system developed by Be Inc. |
| s1 | It was first released in 1995. |
| s1 | Its development was discontinued in 2001. |

Article «Литва» (RU): section `s2` «История»:

| section_id | claim |
|---|---|
| s2 | Литовская государственность ведёт отсчёт от XIII века. |
| s2 | Независимость Литвы восстановлена в 1990 году. |

Avoid claims like «История Литвы богата событиями» (opinion) or «См. также…» (navigation). Avoid claims the other edition cannot possibly check («журнал „X“ назвал её лучшей» — unless the fact itself is central).

Your consent, compensation and data protection are arranged by the organizers separately.
