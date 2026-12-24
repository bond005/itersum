# RU evaluation corpus: legal documents (E7)

[Русский](README_ru.md)

38 official Russian legal documents retrieved 2026-12-24, every one within
[20 000, 80 000] cl100k_base tokens. The E7 manifest selects 20 of them; the
rest are kept as reserve (same sources, same quality gates).

Sources and rights: all texts are official documents of state bodies —
**not subject to copyright** (art. 1259(6) of the Civil Code of the Russian
Federation). Retrieval pipelines are committed in `scripts/fetch_kremlin_laws.py`,
`scripts/fetch_kremlin_batch*.py`, `scripts/fetch_vsrf_reviews.py`,
`scripts/fetch_vsrf_extra.py`.

## Selected 20 (the manifest)

| id | kind | title | tokens | source |
|---|---|---|---|---|
| zk | code | Земельный кодекс РФ | 40 380 | pravo.gov.ru nd=102073184 |
| gradkodeks | code | Градостроительный кодекс РФ | 46 797 | pravo.gov.ru nd=102090643 |
| sk | code | Семейный кодекс РФ | 34 356 | pravo.gov.ru nd=102038925 |
| fz-115-otmyvanie | federal law | 115-ФЗ О противодействии легализации (отмыванию) доходов | 79 647 | kremlin.ru acts/bank/49050 |
| fz-248-goskontrol | federal law | 248-ФЗ О государственном контроле (надзоре) | 73 753 | kremlin.ru acts/bank/45790 |
| fz-129-registraciya | federal law | 129-ФЗ О государственной регистрации юрлиц | 62 534 | kremlin.ru acts/bank/17299 |
| fz-400-strahovye-pensii | federal law | 400-ФЗ О страховых пенсиях | 59 489 | kremlin.ru acts/bank/38043 |
| fz-99-licenzirovanie | federal law | 99-ФЗ О лицензировании отдельных видов деятельности | 47 918 | kremlin.ru acts/bank/33139 |
| fz-184-tehregulirovanie | federal law | 184-ФЗ О техническом регулировании | 39 733 | kremlin.ru acts/bank/18977 |
| fz-63-elektronnaya-podpis | federal law | 63-ФЗ Об электронной подписи | 34 556 | kremlin.ru acts/bank/32938 |
| vsrf-obzor-4-2021 | court practice | Обзор судебной практики ВС РФ № 4 (2021) | 78 340 | vsrf.ru documents/all/30810 |
| vsrf-obzor-2-2025 | court practice | Обзор судебной практики ВС РФ № 2 (2025) | 77 113 | vsrf.ru documents/all/34521 |
| vsrf-intellektualnye-prava | court practice | Обзор по спорам о защите интеллектуальных прав | 74 920 | vsrf.ru documents/all/15153 |
| vsrf-pensionnye-spory | court practice | Обзор практики по пенсионным спорам | 59 173 | vsrf.ru documents/all/33731 |
| vsrf-bankrotstvo-grazhdan | court practice | Обзор по делам о банкротстве граждан | 52 399 | vsrf.ru documents/all/34516 |
| vsrf-potrebiteli-2024 | court practice | Обзор по делам о защите прав потребителей (2024) | 41 829 | vsrf.ru documents/all/33968 |
| vsrf-kontraktnaya-sistema | court practice | Обзор применения законодательства о контрактной системе | 40 137 | vsrf.ru documents/all/16152 |
| vsrf-ekologiya-2022 | court practice | Обзор по применению законодательства об охране окружающей среды | 33 622 | vsrf.ru documents/all/31275 |
| vsrf-fin-uslugi | court practice | Обзор по защите прав потребителей финансовых услуг | 29 588 | vsrf.ru documents/all/23997 |
| vsrf-inostrannye-investory | court practice | Обзор по спорам о защите иностранных инвесторов | 21 808 | vsrf.ru documents/all/16243 |

## Reserve (18)

- Federal laws: fz-123-pozharnaya (69 047), fz-79-gossluzhba (65 258),
  fz-173-valyutnoe (58 194), fz-38-reklama (53 616), fz-209-maly-biznes (53 102),
  fz-294-kontrol-yurlits (49 373), fz-217-sadovodstvo (43 881),
  fz-95-partii (42 270).
- Court practice: vsrf-obzor-2-2026 (73 575), vsrf-obzor-1-2026 (73 263),
  vsrf-obzor-3-2026 (71 991), vsrf-obzor-1-2022 (69 091), vsrf-obzor-1-2025 (65 117),
  vsrf-obzor-1-2023 (64 779), vsrf-pensii-2025 (49 989), vsrf-trudovoy-dogovor (58 200),
  vsrf-adm-otvetstvennost-2025 (40 482), vsrf-potrebiteli-2023 (36 229).

## Annotation layout (in progress)

`annotations/<doc_id>/` — two independent annotator drafts and the final
reference:

- `annotations/<doc_id>/a1.md` — annotator 1 (≤ 500 tokens, factual only)
- `annotations/<doc_id>/a2.md` — annotator 2
- `annotations/<doc_id>/final.md` — adjudicator's final reference
- annotation IDs recorded in `manifest.json`

See the self-contained participant instructions in
[PROTOCOL.md](annotate/PROTOCOL.md) / [PROTOCOL_ru.md](annotate/PROTOCOL_ru.md),
the adjudicator instructions in
[ARBITRATION.md](annotate/ARBITRATION.md) / [ARBITRATION_ru.md](annotate/ARBITRATION_ru.md),
and the task list with volumes and reading-time estimates in
[TASKS_ru.md](annotate/TASKS_ru.md).
