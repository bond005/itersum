#!/usr/bin/env python3
"""E7: сборщик федеральных законов с kremlin.ru — третий набор кандидатов.

См. fetch_kremlin_laws.py; тот же механизм, список — законы среднего
размера, с поправками укладывающиеся в 20–80 тыс. токенов.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fetch_kremlin_laws import COUNTER, OUT, fetch_doc, search  # noqa: E402


def main() -> int:
    candidates = [
        ("fz-3-policiya", "о полиции", "07.02.2011", "08.02.2011"),
        ("fz-123-pozharnaya", "о требованиях пожарной безопасности", "22.07.2008", "23.07.2008"),
        ("fz-190-teplosnabzhenie", "о теплоснабжении", "27.07.2010", "28.07.2010"),
        ("fz-35-elektroenergetika", "об электроэнергетике", "26.03.2003", "27.03.2003"),
        ("fz-135-konkurenciya", "о защите конкуренции", "26.07.2006", "27.07.2006"),
        ("fz-248-goskontrol", "о государственном контроле", "31.07.2020", "01.08.2020"),
        ("fz-7-okruzhayushchaya", "об охране окружающей среды", "10.01.2002", "11.01.2002"),
        ("fz-52-sanepid", "о санитарно-эпидемиологическом благополучии", "30.03.1999", "31.03.1999"),
        ("fkz-5-referendum", "о референдуме российской федерации", "28.06.2004", "29.06.2004"),
        ("fz-184-tehregulirovanie", "о техническом регулировании", "27.12.2002", "28.12.2002"),
        ("fz-400-strahovye-pensii", "о страховых пенсиях", "28.12.2013", "29.12.2013"),
        ("fz-99-licenzirovanie", "о лицензировании отдельных видов", "04.05.2011", "05.05.2011"),
        ("fz-2202-prokuratura", "о прокуратуре российской федерации", "17.01.1992", "18.01.1992"),
        ("fz-115-otmyvanie", "о противодействии легализации", "07.08.2001", "08.08.2001"),
        ("fz-217-sadovodstvo", "о ведении гражданами садоводства", "29.07.2017", "30.07.2017"),
        ("fz-79-gossluzhba", "о государственной гражданской службе", "27.07.2004", "28.07.2004"),
        ("fz-38-reklama", "о рекламе", "13.03.2006", "14.03.2006"),
        ("fz-294-kontrol-yurlits", "о защите прав юридических лиц", "26.12.2008", "27.12.2008"),
        ("fz-442-socobsluzhivanie", "об основах социального обслуживания", "28.12.2013", "29.12.2013"),
        ("fz-29-pishchevye", "о качестве и безопасности пищевых продуктов", "02.01.2000", "03.01.2000"),
        ("fz-173-valyutnoe", "о валютном регулировании", "10.12.2003", "11.12.2003"),
        ("fz-115-inostrancy", "о правовом положении иностранных граждан", "25.07.2002", "26.07.2002"),
        ("fz-102-ipoteka", "об ипотеке", "16.07.1998", "17.07.1998"),
        ("fz-76-voennosluzhashchie", "о статусе военнослужащих", "27.05.1998", "28.05.1998"),
        ("fz-67-izbiratelnye", "об основных гарантиях избирательных прав", "12.06.2002", "13.06.2002"),
        ("fz-15-tabak", "об охране здоровья граждан от воздействия", "23.02.2013", "24.02.2013"),
        ("fz-129-registraciya", "о государственной регистрации юридических лиц", "08.08.2001", "09.08.2001"),
        ("fz-209-maly-biznes", "о развитии малого и среднего предпринимательства", "24.07.2007", "25.07.2007"),
        ("fz-63-elektronnaya-podpis", "об электронной подписи", "06.04.2011", "07.04.2011"),
        ("fz-174-ekoekspertiza", "об экологической экспертизе", "23.11.1995", "24.11.1995"),
        ("fz-95-partii", "о политических партиях", "11.07.2001", "12.07.2001"),
        ("fz-184-obshchie-principy", "об общих принципах организации законодательных", "06.10.1999", "07.10.1999"),
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    for doc_id, query, since, till in candidates:
        if (OUT / f"{doc_id}.txt").exists():
            print(f"{doc_id}\tALREADY-SAVED", flush=True)
            continue
        print(f"{doc_id}\tSEARCHING\t{query}", flush=True)
        try:
            hits = search(query, since, till)
        except Exception as exc:
            print(f"{doc_id}\tSEARCH-FAIL\t{type(exc).__name__}: {exc}")
            time.sleep(15)
            continue
        if not hits:
            print(f"{doc_id}\tNO-HITS\t{query}")
            continue
        bank_id, hit_title = hits[0]
        if len(hits) > 1:
            print(f"{doc_id}\tNOTE\t{len(hits)} hits, using first")
        try:
            title, text = fetch_doc(bank_id)
        except Exception as exc:
            print(f"{doc_id}\tFETCH-FAIL\t{type(exc).__name__}: {exc}")
            time.sleep(15)
            continue
        tokens = COUNTER.count(text)
        print(f"{doc_id}\t{tokens}\tchars={len(text)}\tbank={bank_id}\t{title[:60]}")
        print(f"  search hit: {hit_title[:100]}")
        if 20_000 <= tokens <= 80_000:
            (OUT / f"{doc_id}.txt").write_text(text, encoding="utf-8")
            print(f"  -> saved {doc_id}.txt")
        else:
            print("  -> OUT OF RANGE, skipped")
        time.sleep(3)
    return 0


if __name__ == "__main__":
    sys.exit(main())
