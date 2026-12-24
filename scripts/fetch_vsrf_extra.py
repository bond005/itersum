#!/usr/bin/env python3
"""E7: дополнительный набор тематических обзоров ВС РФ с vsrf.ru."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import html as html_mod  # noqa: E402
import re  # noqa: E402

from fetch_vsrf_reviews import (  # noqa: E402
    COUNTER,
    OUT,
    extract_article,
    find_pdf_url,
    get,
    get_bytes,
    pdf_to_text,
)


def main() -> int:
    candidates = [
        ("vsrf-intellektualnye-prava", 15153, "споров о защите интеллектуальных"),
        ("vsrf-servitut", 15912, "об установлении сервитута"),
        ("vsrf-kontraktnaya-sistema", 16152, "о контрактной системе"),
        ("vsrf-inostrannye-investory", 16243, "защитой иностранных инвесторов"),
        ("vsrf-arest-imushchestva", 27668, "наложении ареста на имущество"),
        ("vsrf-neuchetnoe-potreblenie", 30619, "неучтенного потребления воды"),
        ("vsrf-trudovoy-dogovor", 31088, "заключением трудового договора"),
        ("vsrf-potrebiteli-2023", 33038, "о защите прав потребителей"),
        ("vsrf-pensionnye-spory", 33731, "по пенсионным спорам"),
        ("vsrf-narkotiki", 33761, "незаконным оборотом наркотич"),
        ("vsrf-strahovanie-2024", 34047, "об обязательном страховании"),
        ("vsrf-indeksaciya", 34122, "индексацией присужденных"),
        ("vsrf-adm-otvetstvennost-2025", 34364, "административной ответственности за наруш"),
        ("vsrf-pensii-2025", 35267, "пенсионным обеспечением лиц"),
        ("vsrf-osparivanie-npa-2026", 35481, "оспаривании нормативных правовых"),
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    for doc_id, vsrf_id, expected in candidates:
        if (OUT / f"{doc_id}.txt").exists():
            print(f"{doc_id}\tALREADY-SAVED", flush=True)
            continue
        url = f"https://www.vsrf.ru/documents/all/{vsrf_id}/"
        print(f"{doc_id}\tFETCHING\t{vsrf_id}", flush=True)
        try:
            html = get(url)
        except Exception as exc:
            print(f"{doc_id}\tFETCH-FAIL\t{type(exc).__name__}: {exc}")
            continue
        title_match = re.search(r"<title>(.*?)</title>", html, re.S)
        title = (
            html_mod.unescape(re.sub(r"<[^>]+>", "", title_match.group(1))).strip()
            if title_match
            else "?"
        )
        text = extract_article(html)
        source = "html"
        if len(text) < 5000:
            pdf_url = find_pdf_url(html)
            if pdf_url:
                try:
                    raw = get_bytes(pdf_url, tries=8, timeout=60)
                    text = pdf_to_text(raw)
                    source = "pdf"
                except Exception as exc:
                    print(f"{doc_id}\tPDF-FAIL\t{type(exc).__name__}: {exc}")
        tokens = COUNTER.count(text)
        ok_title = expected[:50].lower() in title.lower() or expected[:40].lower() in text.lower()
        print(
            f"{doc_id}\t{tokens}\tchars={len(text)}\tsource={source}\ttitle_ok={ok_title}\t{title[:70]}"
        )
        if not ok_title:
            print("  -> TITLE MISMATCH, skipped")
            continue
        if 20_000 <= tokens <= 80_000:
            (OUT / f"{doc_id}.txt").write_text(text, encoding="utf-8")
            print(f"  -> saved {doc_id}.txt")
        else:
            print("  -> OUT OF RANGE, skipped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
