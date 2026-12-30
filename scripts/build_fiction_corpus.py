"""E7-D3: build the RU fiction sub-corpus (texts + Wikipedia plot references).

For each work: fetch the Wikisource main page and its subpages (transclusions
expand via action=parse); works come in two structures — container pages
(depth-1 «Том/Часть», each holding a big part) or direct chapter pages
(depth ≥ 2). Strategy: use depth-1 pages when any of them is substantial,
otherwise every page except the pre-reform-orthography duplicates («/ДО») and
scan pages. The reference is the Wikipedia «Сюжет» section plus its nested
subsections; URLs are revision-pinned (oldid). Writes texts, references and
the manifest under data/ru-corpus/fiction/.

Usage:
    python scripts/build_fiction_corpus.py
"""

from __future__ import annotations

import html as html_lib
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, date
from pathlib import Path

WIKISOURCE_API = "https://ru.wikisource.org/w/api.php"
WIKIPEDIA_API = "https://ru.wikipedia.org/w/api.php"
USER_AGENT = "itersum-fiction-build/0.1 (research evaluation corpus)"

OUTPUT_DIR = Path("data/ru-corpus/fiction")

WORKS = [
    ("voyna-i-mir", "Война и мир (Толстой)", "Война и мир", "роман"),
    ("anna-karenina", "Анна Каренина (Толстой)", "Анна Каренина", "роман"),
    ("prestuplenie-i-nakazanie", "Преступление и наказание (Достоевский)",
     "Преступление и наказание", "роман"),
    ("bratya-karamazovy", "Братья Карамазовы (Достоевский)", "Братья Карамазовы", "роман"),
    ("myortvye-dushi", "Мёртвые души (Гоголь)", "Мёртвые души", "поэма"),
    ("otcy-i-deti", "Отцы и дети (Тургенев)", "Отцы и дети", "роман"),
    ("oblomov", "Обломов (Гончаров)", "Обломов", "роман"),
    ("soboryane", "Соборяне (Лесков)", "Соборяне", "роман-хроника"),
    ("gospoda-golovlyovy", "Господа Головлёвы (Салтыков-Щедрин)", "Господа Головлёвы", "роман"),
    ("geroi-nashego-vremeni", "Герой нашего времени (Лермонтов)", "Герой нашего времени", "роман"),
    # E7-D4: расширение до 30 произведений (подтверждено зондом 30.12.2026).
    ("idiot", "Идиот (Достоевский)", "Идиот (роман)", "роман"),
    ("unizhennye-i-oskorblennye", "Униженные и оскорблённые (Достоевский)",
     "Униженные и оскорблённые", "роман"),
    ("voskresenie", "Воскресение (Толстой)", "Воскресение (роман)", "роман"),
    ("kazaki", "Казаки (Толстой)", "Казаки (повесть)", "повесть"),
    ("rudin", "Рудин (Тургенев)", "Рудин (роман)", "роман"),
    ("dvoryanskoe-gnezdo", "Дворянское гнездо (Тургенев)", "Дворянское гнездо", "роман"),
    ("nakanune", "Накануне (Тургенев)", "Накануне (роман)", "роман"),
    ("dym", "Дым (Тургенев)", "Дым (роман)", "роман"),
    ("obryv", "Обрыв (Гончаров)", "Обрыв (роман)", "роман"),
    ("obyknovennaya-istoriya", "Обыкновенная история (Гончаров)", "Обыкновенная история", "роман"),
    ("taras-bulba", "Тарас Бульба (Гоголь)", "Тарас Бульба", "повесть"),
    ("istoriya-odnogo-goroda", "История одного города (Салтыков-Щедрин)",
     "История одного города", "сатирическая хроника"),
    ("ocharovannyj-strannik", "Очарованный странник (Лесков)", "Очарованный странник", "повесть"),
    ("kapitanskaya-dochka", "Капитанская дочка (Пушкин)", "Капитанская дочка",
     "исторический роман"),
    ("smert-ivana-ilicha", "Смерть Ивана Ильича (Толстой)", "Смерть Ивана Ильича", "повесть"),
    ("my", "Мы (Замятин)", "Мы (роман)", "роман-антиутопия"),
    ("dvenadcat-stulev", "Двенадцать стульев (Ильф и Петров)", "Двенадцать стульев",
     "сатирический роман"),
    ("belaya-gvardiya", "Белая гвардия (Булгаков)", "Белая гвардия (роман)", "роман"),
    ("mat", "Мать (Горький)", "Мать (роман)", "роман"),
    ("zheleznyj-potok", "Железный поток (Серафимович)", "Железный поток (роман)", "роман"),
]

RIGHTS_NOTE = (
    "общественное достояние (автор умер более 70 лет назад); текст — "
    "Викитека, сюжетный эталон — RU-Википедия (CC BY-SA)"
)


def api_get(url: str, params: dict[str, str]) -> dict:
    query = urllib.parse.urlencode(params)
    request = urllib.request.Request(f"{url}?{query}", headers={"User-Agent": USER_AGENT})
    for attempt in range(8):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt < 7:
                time.sleep(10 * (attempt + 1))
                continue
            raise
        except (urllib.error.URLError, TimeoutError, OSError):
            # временные сетевые сбои (SSL-рукопожатие, обрыв) — ретрай
            if attempt < 7:
                time.sleep(10 * (attempt + 1))
                continue
            raise
        time.sleep(1.0)


def strip_html(raw_html: str) -> str:
    text = re.sub(r"<(ref|table|gallery)[^>]*>.*?</\1>", " ", raw_html, flags=re.S)
    text = re.sub(r"<br\s*/?>", "\n", text)
    text = re.sub(r"</p>", "\n", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html_lib.unescape(text)
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def page_text(site_api: str, title: str) -> str:
    data = api_get(
        site_api,
        {"action": "parse", "page": title, "prop": "text", "format": "json", "formatversion": "2"},
    )
    return strip_html(data["parse"]["text"])


def page_revision(site_api: str, title: str) -> tuple[str, str]:
    data = api_get(
        site_api,
        {
            "action": "query",
            "prop": "revisions",
            "titles": title,
            "rvprop": "ids|timestamp",
            "format": "json",
            "formatversion": "2",
        },
    )
    page = data["query"]["pages"][0]
    if "revisions" not in page:
        raise SystemExit(f"page {title!r} has no revisions (missing?)")
    revision = page["revisions"][0]
    return str(revision["revid"]), str(revision["timestamp"])


def subpages(main: str) -> list[str]:
    data = api_get(
        WIKISOURCE_API,
        {
            "action": "query",
            "list": "allpages",
            "apprefix": main + "/",
            "aplimit": "500",
            "format": "json",
            "formatversion": "2",
        },
    )
    prefix = main + "/"
    return [page["title"] for page in data["query"]["allpages"] if page["title"].startswith(prefix)]


def is_metadata_page(title: str, prefix: str) -> bool:
    rest = title[len(prefix):]
    return rest.endswith("/ДО") or rest.endswith("/Скан") or "/ДО/" in rest


def fetch_text(main: str) -> tuple[str, int]:
    main_text = page_text(WIKISOURCE_API, main)
    subs = [title for title in subpages(main) if not is_metadata_page(title, main + "/")]
    prefix = main + "/"
    depth1 = [title for title in subs if title[len(prefix):].count("/") == 0]
    chosen: list[str]
    if depth1:
        sizes = {title: len(page_text(WIKISOURCE_API, title)) for title in depth1}
        chosen = depth1 if max(sizes.values(), default=0) > 20_000 else subs
    else:
        chosen = subs
    parts = [main_text]
    for title in chosen:
        text = page_text(WIKISOURCE_API, title)
        if len(text) > 1_000:  # непустые страницы; мелкие служебные отсеиваются
            parts.append(text)
    return "\n\n".join(parts), len(chosen)


def plot_text(article: str) -> str:
    sections = api_get(
        WIKIPEDIA_API,
        {
            "action": "parse",
            "page": article,
            "prop": "sections",
            "format": "json",
            "formatversion": "2",
        },
    )["parse"]["sections"]
    start = next(
        (section for section in sections if section["line"].strip().lower() == "сюжет"),
        None,
    )
    if start is None:
        raise SystemExit(f"{article}: no «Сюжет» section")
    indices = [start["index"]]
    for section in sections:
        if section["index"] <= start["index"]:
            continue
        if int(section["toclevel"]) > int(start["toclevel"]):
            indices.append(section["index"])
        else:
            break
    parts = []
    for index in indices:
        data = api_get(
            WIKIPEDIA_API,
            {
                "action": "parse",
                "page": article,
                "prop": "text",
                "section": str(index),
                "format": "json",
                "formatversion": "2",
            },
        )
        parts.append(strip_html(data["parse"]["text"]))
    return "\n\n".join(parts)


def _manifest_entry(
    work_id: str,
    text_path: Path,
    reference_path: Path,
    wikisource_main: str,
    wikipedia_article: str,
    retrieved: str,
    source_revid: str,
    source_timestamp: str,
    ref_revid: str,
    ref_timestamp: str,
    work_kind: str = "роман",
) -> dict[str, str]:
    return {
        "id": work_id,
        "path": str(text_path),
        "reference_path": str(reference_path),
        "source_url": (
            "https://ru.wikisource.org/w/index.php?title="
            + urllib.parse.quote(wikisource_main.replace(" ", "_"))
            + f"&oldid={source_revid}"
        ),
        "reference_url": (
            "https://ru.wikipedia.org/w/index.php?title="
            + urllib.parse.quote(wikipedia_article.replace(" ", "_"))
            + f"&oldid={ref_revid}"
        ),
        "retrieved": retrieved,
        "source_revision": source_revid,
        "source_timestamp": source_timestamp,
        "reference_revision": ref_revid,
        "reference_timestamp": ref_timestamp,
        "kind": work_kind,
        "rights_note": RIGHTS_NOTE,
    }


def build() -> None:
    texts_dir = OUTPUT_DIR / "texts"
    references_dir = OUTPUT_DIR / "references"
    texts_dir.mkdir(parents=True, exist_ok=True)
    references_dir.mkdir(parents=True, exist_ok=True)
    retrieved = date.today().isoformat()
    documents = []
    for work_id, wikisource_main, wikipedia_article, work_kind in WORKS:
        text_path = texts_dir / f"{work_id}.txt"
        reference_path = references_dir / f"{work_id}.txt"
        if text_path.exists() and reference_path.exists() and text_path.stat().st_size > 50_000:
            print(f"=== {work_id}: already built, fetching revisions...", flush=True)
            source_revid, source_timestamp = page_revision(WIKISOURCE_API, wikisource_main)
            ref_revid, ref_timestamp = page_revision(WIKIPEDIA_API, wikipedia_article)
            documents.append(
                _manifest_entry(
                    work_id, text_path, reference_path, wikisource_main, wikipedia_article,
                    retrieved, source_revid, source_timestamp, ref_revid, ref_timestamp,
                    work_kind,
                )
            )
            continue
        print(f"=== {work_id}: fetching the text...", flush=True)
        full_text, pages_used = fetch_text(wikisource_main)
        print(
            f"=== {work_id}: text {len(full_text)} chars ({pages_used} pages); plot...",
            flush=True,
        )
        plot = plot_text(wikipedia_article)
        print(f"=== {work_id}: plot {len(plot)} chars", flush=True)
        (texts_dir / f"{work_id}.txt").write_text(full_text, encoding="utf-8")
        (references_dir / f"{work_id}.txt").write_text(plot, encoding="utf-8")
        source_revid, source_timestamp = page_revision(WIKISOURCE_API, wikisource_main)
        ref_revid, ref_timestamp = page_revision(WIKIPEDIA_API, wikipedia_article)
        documents.append(
            _manifest_entry(
                work_id, text_path, reference_path, wikisource_main, wikipedia_article,
                retrieved, source_revid, source_timestamp, ref_revid, ref_timestamp,
                work_kind,
            )
        )
    manifest = {
        "documents": documents,
        "built_at": str(UTC),
    }
    (OUTPUT_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"manifest: {OUTPUT_DIR}/manifest.json ({len(documents)} documents)")


if __name__ == "__main__":
    sys.exit(build())
