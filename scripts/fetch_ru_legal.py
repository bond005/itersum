#!/usr/bin/env python3
"""E7: сборщик юридических документов с pravo.gov.ru (официальный портал).

Для каждого кандидата (nd-номер портала) скачивает полный текст через
``doc_itself``, проверяет заголовок, вырезает текст документа (теги <p>,
от заголовка до подписи), считает токены cl100k_base и печатает сводку.
Тексты сохраняются в data/ru-corpus/legal/<id>.txt.
"""
import html as html_mod
import re
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from itersum.infra.tokens import TokenCounter

COUNTER = TokenCounter(backend="tiktoken", model_name="gpt-4o-mini")
OUT = Path(__file__).resolve().parents[1] / "data" / "ru-corpus" / "legal"
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64)"}


def fetch(nd: str) -> str:
    url = f"http://pravo.gov.ru/proxy/ips/?doc_itself=&nd={nd}&page=1&rdk=0#I0"
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=90) as resp:
        raw = resp.read()
    return str(raw.decode("cp1251", errors="replace"))


def extract_text(html: str) -> str:
    html = re.sub(r"<script.*?</script>", " ", html, flags=re.S | re.I)
    html = re.sub(r"<style.*?</style>", " ", html, flags=re.S | re.I)
    html = re.sub(r"</p>", "\n", html, flags=re.I)
    html = re.sub(r"<br\s*/?>", "\n", html, flags=re.I)
    text = re.sub(r"<[^>]+>", " ", html)
    text = html_mod.unescape(text)
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.split("\n")]
    lines = [line for line in lines if line]
    # начало: первая строка с классом T — заголовок документа; конец — подпись.
    joined = "\n".join(lines)
    start = joined.find("Гражданский кодекс") if "Гражданский кодекс" in joined else 0
    end = joined.rfind("Москва, Кремль")
    if end == -1:
        end = joined.rfind("Президент Российской Федерации")
        if end != -1:
            end = joined.find("\n", end) + 1
    else:
        end = joined.find("\n", end) + 1
    body = joined[start:end if end else len(joined)]
    return "\n".join(line for line in body.split("\n") if line).strip()


def main() -> int:
    candidates = {
        "102110716": "gk4",
        "102074293": "tk",
        "102084058": "zhk",
        "102073184": "zk",
        "102090643": "gradkodeks",
        "102107043": "vodny",
        "102107073": "lesnoy",
        "102045381": "vozdushny",
        "102078828": "gpk",
        "102090226": "apk",
        "102041920": "gk3",
        "102041927": "sk",
        "102039276": "gk2",
        "102074277": "koap",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    for nd, doc_id in candidates.items():
        try:
            html = fetch(nd)
        except Exception as exc:
            print(f"{doc_id}\tFETCH-FAIL\t{type(exc).__name__}: {exc}")
            continue
        title_match = re.search(r"<title>(.*?)</title>", html, re.S)
        title = html_mod.unescape(title_match.group(1)).strip() if title_match else "?"
        text = extract_text(html)
        tokens = COUNTER.count(text)
        print(f"{doc_id}\t{tokens}\tchars={len(text)}\t{title[:80]}")
        if 20_000 <= tokens <= 80_000:
            (OUT / f"{doc_id}.txt").write_text(text, encoding="utf-8")
            print(f"  -> saved {doc_id}.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
