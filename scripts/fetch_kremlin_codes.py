#!/usr/bin/env python3
"""E7: сборщик кодексов с kremlin.ru (тексты в действующей редакции).

См. fetch_kremlin_laws.py — тот же механизм, другой список кандидатов.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import time  # noqa: E402

from fetch_kremlin_laws import COUNTER, OUT, fetch_doc, search  # noqa: E402


def main() -> int:
    # (id, поисковое название, дата с, дата по)
    candidates = [
        ("zhk", "жилищный кодекс российской федерации", "29.12.2004", "30.12.2004"),
        ("lesnoy-kodeks", "лесной кодекс", "04.12.2006", "05.12.2006"),
        ("vodny-kodeks", "водный кодекс", "03.06.2006", "04.06.2006"),
        ("uik", "уголовно-исполнительный кодекс", "08.01.1997", "09.01.1997"),
        ("kas", "кодекс административного судопроизводства", "08.03.2015", "09.03.2015"),
        ("apk", "арбитражный процессуальный кодекс", "24.07.2002", "25.07.2002"),
        ("gk3", "гражданского кодекса российской федерации", "26.11.2001", "27.11.2001"),
        ("ktm", "кодекс торгового мореплавания", "30.04.1999", "01.05.1999"),
        ("kvvt", "кодекс внутреннего водного транспорта", "07.03.2001", "08.03.2001"),
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    for doc_id, query, since, till in candidates:
        print(f"{doc_id}\tSEARCHING\t{query}", flush=True)
        try:
            hits = search(query, since, till)
        except Exception as exc:
            print(f"{doc_id}\tSEARCH-FAIL\t{type(exc).__name__}: {exc}")
            time.sleep(10)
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
            continue
        tokens = COUNTER.count(text)
        print(f"{doc_id}\t{tokens}\tchars={len(text)}\tbank={bank_id}\t{title[:60]}")
        print(f"  search hit: {hit_title[:100]}")
        if 20_000 <= tokens <= 80_000:
            (OUT / f"{doc_id}.txt").write_text(text, encoding="utf-8")
            print(f"  -> saved {doc_id}.txt")
        else:
            print("  -> OUT OF RANGE, skipped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
