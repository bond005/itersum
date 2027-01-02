"""H10-D6a milestone 4: D4a register candidate builders.

Сборщики строят строки-кандидаты ``register.jsonl`` (вне отслеживаемых файлов)
из закрытого списка источников H10-corpus: IBM MTRAG (A, EN), выгрузки
Википедии RU/EN (B/C) и заказанные экспертные задания. Права по умолчанию —
запрещены (``use_ok/send_ok/redistribute_ok = false``) до проверки
руководителя: код никогда сам не переключает права. Каждая выпущенная строка
обязана проходить проверку этапа ``sources``; решения о включении остаются за
руководителем и рецензентами.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from itersum.evaluation.h10.errors import InvalidInputError

REGISTER_FIELDS = (
    "dataset",
    "revision",
    "locator",
    "language",
    "license",
    "attribution",
    "use_ok",
    "send_ok",
    "redistribute_ok",
    "reviewer",
    "review_ref",
    "retrieved_utc",
)
REGISTER_OPTIONAL = ("page_id", "qid", "parent_ids", "domain", "topic_id")
MTRAG_ANSWERABLE = ["ANSWERABLE"]

WIKI_SKIP_SECTIONS = (
    "references",
    "bibliography",
    "further reading",
    "external links",
    "notes",
    "see also",
    "примечания",
    "литература",
    "ссылки",
    "см. также",
)


def register_row(
    *,
    dataset: str,
    revision: str,
    locator: str,
    language: str,
    license: str,
    attribution: str,
    reviewer: str,
    review_ref: str,
    retrieved_utc: str,
    use_ok: bool = False,
    send_ok: bool = False,
    redistribute_ok: bool = False,
    **optional: Any,
) -> dict[str, Any]:
    """Строка реестра D4a; права по умолчанию запрещены, поля проверяются.

    Права включаются только решением руководителя, переданным вызывающей
    стороной (``review_ref`` фиксирует решение).
    """
    for field in ("dataset", "revision", "locator", "language", "license", "attribution",
                  "reviewer", "review_ref", "retrieved_utc"):
        if field not in locals() or not locals()[field]:
            raise InvalidInputError(f"register row: missing {field}")
    row: dict[str, Any] = {
        "dataset": dataset,
        "revision": revision,
        "locator": locator,
        "language": language,
        "license": license,
        "attribution": attribution,
        "use_ok": bool(use_ok),
        "send_ok": bool(send_ok),
        "redistribute_ok": bool(redistribute_ok),
        "reviewer": reviewer,
        "review_ref": review_ref,
        "retrieved_utc": retrieved_utc,
    }
    for key, value in optional.items():
        if value is not None:
            row[key] = value
    return row


def write_register(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Записать реестр каноническим JSONL (одна запись на строку, LF)."""
    path.write_text(
        "".join(
            json.dumps(dict(row), ensure_ascii=False, separators=(",", ":")) + "\n"
            for row in rows
        ),
        encoding="utf-8",
    )


def extract_mtrag(
    source: Path,
    out_dir: Path,
    *,
    revision: str,
    reviewer: str,
    review_ref: str,
    retrieved_utc: str,
    license: str = "Apache-2.0",
    attribution: str = "IBM MTRAG (mt-rag-benchmark)",
    exclude_h9: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Строки-кандидаты A из IBM MTRAG ``reference.jsonl`` (H10-corpus D4a).

    Допускаются только ``Answerability=["ANSWERABLE"]``, ровно один эталон и
    непустые свидетельства; ``instruction`` — текст последней реплики диалога.
    Целиком исключаются диалоги из H9 ``mtrag_tasks.csv`` (``doc_id`` до
    ``<::>``). Для каждой задачи в ``out_dir`` пишется файл-выгрузка (она же
    ``locator``); строки несут права «по умолчанию запрещено».
    """
    try:
        lines = source.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise InvalidInputError(f"cannot read MTRAG source {source}: {exc}") from exc
    h9_tasks: set[str] = set()
    if exclude_h9 is not None:
        try:
            csv_lines = exclude_h9.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            raise InvalidInputError(f"cannot read H9 exclusions {exclude_h9}: {exc}") from exc
        if csv_lines:
            header = csv_lines[0].split(",")
            try:
                column = header.index("doc_id")
            except ValueError as exc:
                raise InvalidInputError(
                    f"H9 exclusions {exclude_h9}: missing doc_id column"
                ) from exc
            for csv_line in csv_lines[1:]:
                cells = csv_line.split(",")
                if column < len(cells):
                    h9_tasks.add(cells[column].split("<::>")[0])
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    skipped: dict[str, int] = {}
    seen: set[str] = set()
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except ValueError as exc:
            raise InvalidInputError(f"{source}:{number}: invalid JSON ({exc})") from exc
        if not isinstance(raw, dict):
            raise InvalidInputError(f"{source}:{number}: row is not a JSON object")
        task_id = str(raw.get("task_id", ""))
        if not task_id or task_id in seen:
            skipped["duplicate_id"] = skipped.get("duplicate_id", 0) + 1
            continue
        seen.add(task_id)
        if task_id.split("<::>")[0] in h9_tasks:
            skipped["h9_excluded"] = skipped.get("h9_excluded", 0) + 1
            continue
        answerability = raw.get("answerability", raw.get("Answerability"))
        targets = raw.get("targets")
        contexts = raw.get("contexts")
        dialogue = raw.get("input")
        if answerability != MTRAG_ANSWERABLE:
            skipped["not_answerable"] = skipped.get("not_answerable", 0) + 1
            continue
        if not isinstance(targets, list) or len(targets) != 1 or not isinstance(targets[0], dict):
            skipped["not_single_target"] = skipped.get("not_single_target", 0) + 1
            continue
        if not isinstance(contexts, list) or not contexts or not all(
            isinstance(item, dict) and str(item.get("text", "")).strip() for item in contexts
        ):
            skipped["no_evidence"] = skipped.get("no_evidence", 0) + 1
            continue
        if not isinstance(dialogue, list) or not dialogue:
            skipped["no_dialogue"] = skipped.get("no_dialogue", 0) + 1
            continue
        last_turn = dialogue[-1]
        if not isinstance(last_turn, dict) or not str(last_turn.get("text", "")).strip():
            skipped["no_question"] = skipped.get("no_question", 0) + 1
            continue
        extraction: dict[str, Any] = {
            "task_id": task_id,
            "instruction": str(last_turn["text"]),
            "history": [
                {"speaker": str(turn.get("speaker", "")), "text": str(turn.get("text", ""))}
                for turn in dialogue
                if isinstance(turn, dict)
            ],
            "contexts": [
                {"document_id": str(item.get("document_id", "")), "text": str(item.get("text", ""))}
                for item in contexts
            ],
            "target": str(targets[0].get("text", "")),
        }
        extraction_path = out_dir / f"mtrag-{task_id}.json"
        extraction_path.write_text(
            json.dumps(extraction, ensure_ascii=False, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        rows.append(
            register_row(
                dataset="mtrag",
                revision=revision,
                locator=str(extraction_path),
                language="en",
                license=license,
                attribution=attribution,
                reviewer=reviewer,
                review_ref=review_ref,
                retrieved_utc=retrieved_utc,
            )
        )
    return rows, skipped


def extract_wikipedia_hf(
    parquet_dir: Path,
    out_dir: Path,
    *,
    language: str,
    revision: str,
    reviewer: str,
    review_ref: str,
    retrieved_utc: str,
    qid_by_page_id: Mapping[int, str] | None = None,
    min_chars: int = 3000,
    max_rows: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Строки-кандидаты из HF-снимка ``wikimedia/wikipedia`` (EN, решение
    руководителя от 02.01.2027). Колонки parquet: ``id, url, title, text``;
    текст очищен, разделы свёрнуты — файл-выгрузка несёт один раздел ``s1``.
    ``qid_by_page_id`` привязывает QID из page_props; провенанс — ``url``
    (``oldid`` для кандидатов короткого списка добирается через API).
    """
    import pyarrow.parquet as pq

    files = sorted(parquet_dir.glob("*.parquet"))
    if not files:
        raise InvalidInputError(f"no parquet files in {parquet_dir}")
    qids = qid_by_page_id or {}
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    skipped: dict[str, int] = {}
    for path in files:
        table = pq.read_table(path)
        for record in table.to_pylist():
            title = str(record.get("title") or "")
            page_id = record.get("id")
            text = str(record.get("text") or "")
            url = str(record.get("url") or "")
            if title.endswith("(disambiguation)") or title.startswith("List of"):
                skipped["disambig_or_list"] = skipped.get("disambig_or_list", 0) + 1
                continue
            if len(text.strip()) < min_chars:
                skipped["too_short"] = skipped.get("too_short", 0) + 1
                continue
            if max_rows is not None and len(rows) >= max_rows:
                skipped["cap"] = skipped.get("cap", 0) + 1
                return rows, skipped
            safe_title = title.replace("/", "_").replace(" ", "_")
            extraction_path = out_dir / f"{language}-{safe_title[:120]}-{page_id}.json"
            extraction = {
                "title": title,
                "page_id": str(page_id),
                "permalink": url,
                "language": language,
                "license": "CC BY-SA 4.0 and GFDL",
                "sections": [{"id": "s1", "title": "lead", "text": text.strip()}],
                "links": [],
            }
            extraction_path.write_text(
                json.dumps(extraction, ensure_ascii=False, separators=(",", ":")) + "\n",
                encoding="utf-8",
            )
            optional: dict[str, Any] = {"page_id": str(page_id)}
            if str(page_id).isdigit():
                qid = qids.get(int(page_id))
                if qid is not None:
                    optional["qid"] = qid
            rows.append(
                register_row(
                    dataset="wikipedia",
                    revision=revision,
                    locator=str(extraction_path),
                    language=language,
                    license="CC BY-SA 4.0 and GFDL",
                    attribution=f"Wikipedia contributors, «{title}», {url}",
                    reviewer=reviewer,
                    review_ref=review_ref,
                    retrieved_utc=retrieved_utc,
                    use_ok=True,
                    send_ok=True,
                    redistribute_ok=True,
                    **optional,
                )
            )
    return rows, skipped


def clean_wikitext(wikitext: str) -> dict[str, Any]:
    """Очистить викитекст: разделы с заголовками, проза, внутренние ссылки.

    Шаблоны, таблицы, сноски и секции «Литература/Ссылки/Примечания»
    опускаются (H10-corpus D3); внутренние ссылки собираются отдельно.
    Возвращает ``{"sections": [{"id","title","text"}], "links": [str]}``.
    """
    import mwparserfromhell
    from mwparserfromhell.nodes import Comment, Heading, Tag, Template, Wikilink

    code = mwparserfromhell.parse(wikitext)
    sections: list[dict[str, str]] = []
    links: list[str] = []
    current_title = "lead"
    current: list[str] = []

    def flush() -> None:
        text = "".join(current).strip()
        if text:
            sections.append(
                {
                    "id": f"s{len(sections) + 1}",
                    "title": current_title,
                    "text": text,
                }
            )
        current.clear()

    for node in code.nodes:
        if isinstance(node, Heading) and 2 <= node.level <= 6:
            flush()
            current_title = node.title.strip_code().strip()
            continue
        if isinstance(node, (Comment, Template)):
            continue
        if isinstance(node, Tag):
            if node.tag in ("ref", "references", "table"):
                continue
            try:
                current.append(node.contents.strip_code())
            except Exception:  # pragma: no cover — дефектные узлы
                continue
            continue
        if isinstance(node, Wikilink):
            links.append(str(node.title).strip())
            current.append(str(node.text or node.title))
            continue
        current.append(str(node))
    flush()
    kept = [
        section
        for section in sections
        if section["title"].strip().lower() not in WIKI_SKIP_SECTIONS
    ]
    return {"sections": kept, "links": sorted(set(links))}


def extract_wikipedia(
    dump: Path,
    out_dir: Path,
    *,
    language: str,
    revision: str,
    reviewer: str,
    review_ref: str,
    retrieved_utc: str,
    qid_by_page_id: Mapping[int, str] | None = None,
    min_chars: int = 3000,
    max_rows: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Строки-кандидаты B/C и A из дампа Википедии (H10-corpus D3/D4a).

    Потоково читает ``*-pages-articles-multistream.xml.bz2``, пропускает не
    основной namespace, перенаправления, страницы неоднозначности и списки,
    очищает викитекст (``clean_wikitext``) и пишет файл-выгрузку на страницу
    (``locator``) с разделами, ссылками и провенансом (``page_id``, ``oldid``,
    постоянная ссылка, лицензия, атрибуция). ``qid_by_page_id`` привязывает
    QID из page_props; права — по решению руководителя в ``review_ref``.
    Возвращает ``(rows, skipped)`` со счётчиками причин пропуска.
    """
    import bz2
    import xml.etree.ElementTree as ET

    def local_name(tag: str) -> str:
        return tag.rsplit("}", 1)[-1]

    def child(element: Any, name: str) -> Any:
        for node in element:
            if local_name(node.tag) == name:
                return node
        return None

    qids = qid_by_page_id or {}
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    skipped: dict[str, int] = {}
    try:
        with bz2.open(dump, "rt", encoding="utf-8") as handle:
            try:
                for _event, page in ET.iterparse(handle, events=("end",)):
                    if local_name(page.tag) != "page":
                        continue
                    title = child(page, "title")
                    ns_node = child(page, "ns")
                    id_node = child(page, "id")
                    revision_node = child(page, "revision")
                    ns_text = ns_node.text if ns_node is not None else ""
                    title_text = title.text if title is not None else ""
                    page_id = id_node.text if id_node is not None else ""
                    if ns_text.strip() != "0":
                        skipped["namespace"] = skipped.get("namespace", 0) + 1
                        page.clear()
                        continue
                    if child(page, "redirect") is not None:
                        skipped["redirect"] = skipped.get("redirect", 0) + 1
                        page.clear()
                        continue
                    if title_text.endswith("(disambiguation)") or title_text.startswith(
                        "List of"
                    ):
                        skipped["disambig_or_list"] = skipped.get("disambig_or_list", 0) + 1
                        page.clear()
                        continue
                    oldid_node = child(revision_node, "id") if revision_node is not None else None
                    timestamp_node = (
                        child(revision_node, "timestamp") if revision_node is not None else None
                    )
                    text_node = child(revision_node, "text") if revision_node is not None else None
                    oldid = oldid_node.text if oldid_node is not None else ""
                    timestamp = timestamp_node.text if timestamp_node is not None else ""
                    wikitext = text_node.text if text_node is not None else ""
                    wikitext = wikitext or ""
                    if "{{disambig" in wikitext or "{{неоднозначность" in wikitext:
                        skipped["disambig_or_list"] = skipped.get("disambig_or_list", 0) + 1
                        page.clear()
                        continue
                    if len(wikitext.strip()) < min_chars:
                        skipped["too_short"] = skipped.get("too_short", 0) + 1
                        page.clear()
                        continue
                    if max_rows is not None and len(rows) >= max_rows:
                        skipped["cap"] = skipped.get("cap", 0) + 1
                        page.clear()
                        break
                    try:
                        cleaned = clean_wikitext(wikitext)
                    except Exception:  # pragma: no cover — дефектный викитекст
                        skipped["parse_error"] = skipped.get("parse_error", 0) + 1
                        page.clear()
                        continue
                    body = "".join(section["text"] for section in cleaned["sections"])
                    if len(body) < min_chars:
                        skipped["too_short"] = skipped.get("too_short", 0) + 1
                        page.clear()
                        continue
                    if not cleaned["sections"]:
                        skipped["empty_after_cleaning"] = (
                            skipped.get("empty_after_cleaning", 0) + 1
                        )
                        page.clear()
                        continue
                    safe_title = title_text.replace("/", "_").replace(" ", "_")
                    extraction_path = out_dir / f"{language}-{safe_title[:120]}-{page_id}.json"
                    permalink = f"https://{language}.wikipedia.org/?oldid={oldid}"
                    extraction = {
                        "title": title_text,
                        "page_id": page_id,
                        "oldid": oldid,
                        "revision_utc": timestamp,
                        "language": language,
                        "license": "CC BY-SA 4.0 and GFDL",
                        "permalink": permalink,
                        "sections": cleaned["sections"],
                        "links": cleaned["links"],
                    }
                    extraction_path.write_text(
                        json.dumps(extraction, ensure_ascii=False, separators=(",", ":"))
                        + "\n",
                        encoding="utf-8",
                    )
                    optional: dict[str, Any] = {"page_id": page_id}
                    qid = qids.get(int(page_id)) if page_id.isdigit() else None
                    if qid is not None:
                        optional["qid"] = qid
                    rows.append(
                        register_row(
                            dataset="wikipedia",
                            revision=revision,
                            locator=str(extraction_path),
                            language=language,
                            license="CC BY-SA 4.0 and GFDL",
                            attribution=f"Wikipedia contributors, «{title_text}», {permalink}",
                            reviewer=reviewer,
                            review_ref=review_ref,
                            retrieved_utc=retrieved_utc,
                            use_ok=True,
                            send_ok=True,
                            redistribute_ok=True,
                            **optional,
                        )
                    )
                    page.clear()
            except ET.ParseError as exc:  # pragma: no cover
                raise InvalidInputError(f"invalid Wikipedia dump {dump}: {exc}") from exc
    except OSError as exc:
        raise InvalidInputError(f"cannot open Wikipedia dump {dump}: {exc}") from exc
    return rows, skipped
