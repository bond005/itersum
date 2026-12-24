#!/usr/bin/env python3
"""E7: сборщик федеральных законов с kremlin.ru (официальный сайт Президента РФ).

Ищет закон в банке документов /acts/bank/search по названию и дате,
скачивает все страницы текста (/acts/bank/<id>, /acts/bank/<id>/page/N),
вырезает текст документа, считает токены cl100k_base и сохраняет
в data/ru-corpus/legal/<id>.txt (UTF-8).
"""
import html as html_mod
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from itersum.infra.tokens import TokenCounter

COUNTER = TokenCounter(backend="tiktoken", model_name="gpt-4o-mini")
OUT = Path(__file__).resolve().parents[1] / "data" / "ru-corpus" / "legal"
UA = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    )
}
SEARCH_URL = "http://kremlin.ru/acts/bank/search"


def get(url: str, tries: int = 6) -> str:
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=60) as resp:
                return str(resp.read().decode("utf-8", errors="replace"))
        except Exception:
            time.sleep(6 + 3 * i)
    raise RuntimeError(f"failed to fetch {url}")


def search(title: str, since: str, till: str) -> list[tuple[str, str]]:
    """Возвращает список (bank_id, заголовок) по названию и диапазону дат."""
    qs = urllib.parse.urlencode(
        {"title": title, "date_since": since, "date_till": till}
    )
    html = get(SEARCH_URL + "?" + qs)
    items = re.findall(r'<a href="(/acts/bank/\d+)"[^>]*>(.*?)</a>', html, re.S)
    out = []
    for url, title_html in items:
        title = re.sub(r"<[^>]+>", " ", title_html)
        title = html_mod.unescape(re.sub(r"\s+", " ", title)).strip()
        out.append((url.rsplit("/", 1)[-1], title))
    return out


def fetch_doc(bank_id: str) -> tuple[str, str]:
    """Скачивает все страницы документа. Возвращает (заголовок, текст)."""
    first = get(f"http://kremlin.ru/acts/bank/{bank_id}")
    title_match = re.search(r'<h1[^>]*>(.*?)</h1>', first, re.S)
    title = (
        html_mod.unescape(re.sub(r"<[^>]+>", "", title_match.group(1))).strip()
        if title_match
        else "?"
    )
    pages = [first]
    page_no = 2
    while True:
        time.sleep(2.5)  # не дёргать kremlin.ru слишком часто
        url = f"http://kremlin.ru/acts/bank/{bank_id}/page/{page_no}"
        page = get(url)
        pages.append(page)
        if 'Показать следующую страницу' not in page:
            break
        page_no += 1
    text_parts = []
    for page in pages:
        text_parts.append(extract_page_text(page))
    return title, "\n".join(text_parts).strip()


def extract_page_text(html: str) -> str:
    """Вырезает текст документа из страницы kremlin.ru."""
    # только область документа: от <article ...> до </article>
    m = re.search(r"<article[^>]*>.*?</article>", html, re.S)
    if not m:
        return ""
    chunk = m.group(0)
    chunk = re.sub(r"<script.*?</script>", " ", chunk, flags=re.S | re.I)
    chunk = re.sub(r"<style.*?</style>", " ", chunk, flags=re.S | re.I)
    chunk = re.sub(r"</p>", "\n", chunk, flags=re.I)
    chunk = re.sub(r"<br\s*/?>", "\n", chunk, flags=re.I)
    text = re.sub(r"<[^>]+>", " ", chunk)
    text = html_mod.unescape(text)
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.split("\n")]
    lines = [line for line in lines if line]
    # обрезаем служебный хвост: ссылки «Поделиться», подписи сайта
    body = "\n".join(lines)
    cut = body.find("Поделиться")
    if cut != -1:
        body = body[:cut]
    # убрать служебные хвосты заголовка: ссылку «pravo.gov.ru» и блок
    # «Копия в формате PDF … PDF, N МБ»
    body = re.sub(r"\s*pravo\.gov\.ru\s*", " ", body, count=1)
    body = re.sub(
        r"\s*Копия в формате PDF[^\n]*?(?:PDF,\s*[\d.,]+\s*[МК]Б)?\s*$",
        "",
        body,
        flags=re.M,
    )
    return "\n".join(line for line in body.split("\n") if line).strip()


def main() -> int:
    # (id, поисковое название, дата с, дата по) — оригинальные редакции законов
    candidates = [
        ("fz-273-obrazovanie", "об образовании в российской федерации", "29.12.2012", "30.12.2012"),
        ("fz-323-zdravoohranenie", "об основах охраны здоровья граждан", "21.11.2011", "22.11.2011"),
        ("fz-44-kontraktnaya", "о контрактной системе", "05.04.2013", "06.04.2013"),
        ("fz-61-lekarstva", "об обращении лекарственных средств", "12.04.2010", "13.04.2010"),
        ("fz-3-policiya", "о полиции", "07.02.2011", "08.02.2011"),
        ("fz-123-pozharnaya", "о требованиях пожарной безопасности", "22.07.2008", "23.07.2008"),
        ("fz-190-teplosnabzhenie", "о теплоснабжении", "27.07.2010", "28.07.2010"),
        ("fz-35-elektroenergetika", "об электроэнергетике", "26.03.2003", "27.03.2003"),
        ("fz-135-konkurenciya", "о защите конкуренции", "26.07.2006", "27.07.2006"),
        ("fz-248-goskontrol", "о государственном контроле", "31.07.2020", "01.08.2020"),
        ("fz-7-okruzhayushchaya", "об охране окружающей среды", "10.01.2002", "11.01.2002"),
        ("fz-52-sanepid", "о санитарно-эпидемиологическом благополучии", "30.03.1999", "31.03.1999"),
        ("fkz-1-konstitucionny-sud", "о конституционном суде", "21.07.1994", "22.07.1994"),
        ("fkz-5-referendum", "о референдуме российской федерации", "28.06.2004", "29.06.2004"),
        ("fz-184-tehregulirovanie", "о техническом регулировании", "27.12.2002", "28.12.2002"),
        ("fz-400-strahovye-pensii", "о страховых пенсиях", "28.12.2013", "29.12.2013"),
        ("fz-99-licenzirovanie", "о лицензировании отдельных видов", "04.05.2011", "05.05.2011"),
        ("fz-89-othody", "об отходах производства", "24.06.1998", "25.06.1998"),
        ("fz-69-pozharnaya-bezopasnost", "о пожарной безопасности", "21.12.1994", "22.12.1994"),
        ("fz-2202-prokuratura", "о прокуратуре российской федерации", "17.01.1992", "18.01.1992"),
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
        print(
            f"{doc_id}\t{tokens}\tchars={len(text)}\tbank={bank_id}\t{title[:60]}"
        )
        print(f"  search hit: {hit_title[:100]}")
        if 20_000 <= tokens <= 80_000:
            (OUT / f"{doc_id}.txt").write_text(text, encoding="utf-8")
            print(f"  -> saved {doc_id}.txt")
        else:
            print("  -> OUT OF RANGE, skipped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
