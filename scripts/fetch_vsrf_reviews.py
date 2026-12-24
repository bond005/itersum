#!/usr/bin/env python3
"""E7: сборщик обзоров судебной практики ВС РФ с vsrf.ru.

Скачивает страницу документа /documents/all/<id>/ (Next.js SSR — текст
встроен в HTML), вырезает <article>, считает токены cl100k_base и
сохраняет в data/ru-corpus/legal/<id>.txt (UTF-8).

vsrf.ru нестабилен (connection reset / 500) — используется повтор с
паузами. Фильтры списка документов: GET /api/v1/elastic/search c
filter[iblock_code]=documents, filter[data_type]=element,
filter[is_search]=true, filter[search]=... .
"""
import html as html_mod
import random
import re
import ssl
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from itersum.infra.tokens import TokenCounter

COUNTER = TokenCounter(backend="tiktoken", model_name="gpt-4o-mini")
OUT = Path(__file__).resolve().parents[1] / "data" / "ru-corpus" / "legal"
UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)
CTX = ssl.create_default_context()
CTX.check_hostname = False
CTX.verify_mode = ssl.CERT_NONE


def get(url: str, tries: int = 12, timeout: int = 45) -> str:
    last = None
    for _ in range(tries):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": UA, "Accept-Language": "ru-RU,ru;q=0.9"}
            )
            with urllib.request.urlopen(req, timeout=timeout, context=CTX) as r:
                data = r.read()
                if data:
                    return str(data.decode("utf-8", errors="replace"))
        except Exception as exc:
            last = exc
        time.sleep(4 + random.random() * 6)
    raise RuntimeError(f"failed after {tries} tries: {last}")


def get_bytes(url: str, tries: int = 12, timeout: int = 60) -> bytes:
    last = None
    for _ in range(tries):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": UA, "Accept-Language": "ru-RU,ru;q=0.9"}
            )
            with urllib.request.urlopen(req, timeout=timeout, context=CTX) as r:
                data = r.read()
                if data:
                    return bytes(data)
        except Exception as exc:
            last = exc
        time.sleep(4 + random.random() * 6)
    raise RuntimeError(f"failed after {tries} tries: {last}")


def extract_article(html: str) -> str:
    """Вырезает текст документа из <article> страницы vsrf.ru."""
    html = re.sub(r"<script.*?</script>", " ", html, flags=re.S | re.I)
    html = re.sub(r"<style.*?</style>", " ", html, flags=re.S | re.I)
    # рендеринг документа — последний <article> на странице
    starts = [m.start() for m in re.finditer(r"<article\b", html)]
    if not starts:
        return ""
    start = starts[-1]
    end = html.find("</article>", start)
    if end == -1:
        return ""
    chunk = html[start:end]
    chunk = re.sub(r"</p>", "\n", chunk, flags=re.I)
    chunk = re.sub(r"<br\s*/?>", "\n", chunk, flags=re.I)
    chunk = re.sub(r"</(div|h\d|li|tr)>", "\n", chunk, flags=re.I)
    text = re.sub(r"<[^>]+>", " ", chunk)
    text = html_mod.unescape(text)
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.split("\n")]
    lines = [line for line in lines if line]
    return "\n".join(lines).strip()


def find_pdf_url(html: str) -> str | None:
    """Ищет ссылку на PDF-вложение документа."""
    m = re.search(r"/upload/[^\"'\\ ]+\.pdf", html)
    return "https://www.vsrf.ru" + m.group(0) if m else None


def pdf_to_text(data: bytes) -> str:
    """Извлекает текст из PDF через pdftotext, чистит номера страниц."""
    import subprocess
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
        f.write(data)
        pdf_path = f.name
    txt_path = pdf_path[:-4] + ".txt"
    try:
        subprocess.run(
            ["pdftotext", "-layout", pdf_path, txt_path], check=True, timeout=300
        )
        text = Path(txt_path).read_text(encoding="utf-8", errors="replace")
    finally:
        Path(pdf_path).unlink(missing_ok=True)
        Path(txt_path).unlink(missing_ok=True)
    text = text.replace("\f", "\n")
    lines = [line.rstrip() for line in text.split("\n")]
    # вырезаем чистые номера страниц
    lines = [line for line in lines if not re.fullmatch(r"\s*\d{1,3}\s*", line)]
    # схлопываем пустые строки
    out = []
    blank = False
    for line in lines:
        if not line.strip():
            if not blank:
                out.append("")
            blank = True
        else:
            out.append(line)
            blank = False
    return "\n".join(out).strip()


def main() -> int:
    # (id файла, vsrf id, ожидаемое начало заголовка)
    candidates = [
        ("vsrf-obzor-1-2026", 35663, "Обзор судебной практики Верховного Суда Российской Федерации № 1 (2026)"),
        ("vsrf-obzor-2-2026", 36136, "Обзор судебной практики Верховного Суда Российской Федерации № 2 (2026)"),
        ("vsrf-obzor-3-2026", 37961, "Обзор судебной практики Верховного Суда Российской Федерации № 3 (2026)"),
        ("vsrf-obzor-4-2025", 35269, "Обзор судебной практики Верховного Суда Российской Федерации № 4 (2025)"),
        ("vsrf-obzor-3-2025", 34715, "Обзор судебной практики Верховного Суда Российской Федерации № 3 (2025)"),
        ("vsrf-obzor-2-2025", 34521, "Обзор судебной практики Верховного Суда Российской Федерации № 2 (2025)"),
        ("vsrf-obzor-1-2025", 34367, "Обзор судебной практики Верховного Суда Российской Федерации № 1 (2025)"),
        ("vsrf-obzor-2-3-2024", 34051, "Обзор судебной практики Верховного Суда Российской Федерации № 2, 3 (2024)"),
        ("vsrf-obzor-1-2024", 33619, "Обзор судебной практики Верховного Суда Российской Федерации № 1 (2024)"),
        ("vsrf-obzor-3-2023", 33172, "Обзор судебной практики Верховного Суда Российской Федерации № 3 (2023)"),
        ("vsrf-obzor-2-2023", 32658, "Обзор судебной практики Верховного Суда Российской Федерации № 2 (2023)"),
        ("vsrf-obzor-1-2023", 32373, "Обзор судебной практики Верховного Суда Российской Федерации № 1 (2023)"),
        ("vsrf-obzor-2-2022", 31604, "Обзор судебной практики Верховного Суда Российской Федерации № 2 (2022)"),
        ("vsrf-obzor-1-2022", 31180, "Обзор судебной практики Верховного Суда Российской Федерации № 1 (2022)"),
        ("vsrf-obzor-4-2021", 30810, "Обзор судебной практики Верховного Суда Российской Федерации № 4 (2021)"),
        ("vsrf-fin-uslugi", 23997, "Обзор судебной практики по делам, связанным с защитой прав потребителей финансовых услуг"),
        ("vsrf-potrebiteli-2024", 33968, "Обзор судебной практики по делам о защите прав потребителей"),
        ("vsrf-bankrotstvo-grazhdan", 34516, "Обзор судебной практики по делам о банкротстве граждан"),
        ("vsrf-ekologiya-2022", 31275, "Обзор судебной практики по вопросам применения законодательства об охране окружающей среды"),
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    for doc_id, vsrf_id, expected in candidates:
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
                except Exception as exc:
                    print(f"{doc_id}\tPDF-FAIL\t{type(exc).__name__}: {exc}")
                    raw = None
                if raw:
                    try:
                        text = pdf_to_text(raw)
                        source = "pdf"
                    except Exception as exc:
                        print(f"{doc_id}\tPDFTOTEXT-FAIL\t{type(exc).__name__}: {exc}")
        tokens = COUNTER.count(text)
        ok_title = expected[:60].lower() in title.lower() or expected[:40].lower() in text.lower()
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
