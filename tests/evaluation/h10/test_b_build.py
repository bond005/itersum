"""H10-D3a: сборка таблиц B-трека (b_build.py)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from itersum.evaluation.h10.b_build import build_b_tables
from itersum.evaluation.h10.canonical import canonical_sha256, sha256_hex

BINS = (("1-512", 1, 512), ("513-1024", 513, 1024))


def write_jsonl(root: Path, name: str, rows: list[dict[str, Any]]) -> Path:
    path = root / name
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                for row in rows),
        encoding="utf-8",
    )
    return path


def extraction(title: str, sections: list[dict[str, str]]) -> str:
    return json.dumps(
        {
            "title": title,
            "page_id": "1",
            "permalink": "https://example.org",
            "language": "xx",
            "license": "CC BY-SA 4.0 and GFDL",
            "sections": sections,
            "links": [],
        },
        ensure_ascii=False,
    )


def fixture(tmp_path: Path) -> Path:
    """Один QID, две редакции с двумя разделами, 2+2 утверждения."""
    ru_title, en_title, qid = "Литва", "Lithuania", "Q37"
    ru_sections = [
        {"id": "s1", "title": "lead", "text": "Литва — государство в Европе."},
        {"id": "s2", "title": "История", "text": "Независимость восстановлена в 1990."},
    ]
    en_sections = [
        {"id": "s1", "title": "lead", "text": "Lithuania is a country in Europe."},
    ]
    (tmp_path / f"ru-{ru_title}.json").write_text(extraction(ru_title, ru_sections))
    (tmp_path / f"en-{en_title}.json").write_text(extraction(en_title, en_sections))
    for lang, title in (("ru", ru_title), ("en", en_title)):
        register = tmp_path / f"register-{lang}.jsonl"
        register.write_text(
            json.dumps(
                {
                    "dataset": "wikipedia", "revision": "r",
                    "locator": str(tmp_path / f"{lang}-{title}.json"),
                    "language": lang, "license": "CC", "attribution": "a",
                    "use_ok": True, "send_ok": True, "redistribute_ok": True,
                    "reviewer": "lead", "review_ref": "r1", "retrieved_utc": "t",
                    "page_id": "1", "qid": qid,
                },
                ensure_ascii=False, separators=(",", ":"),
            )
            + "\n"
        )
    write_jsonl(
        tmp_path, "wiki-curated.jsonl",
        [{"qid": qid, "ru_title": ru_title, "en_title": en_title,
          "domain": "география", "topic": "страны", "independence": "independent",
          "dates_notes": "dates_ok"}],
    )
    claims_path = tmp_path / "wiki-claims.tsv"
    with claims_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["qid", "language", "title", "section_id", "claim", "notes"])
        writer.writerow([qid, "ru", ru_title, "s1", "Литва — государство в Европе.", ""])
        writer.writerow([qid, "ru", ru_title, "s2", "Независимость восстановлена в 1990.", ""])
        writer.writerow([qid, "en", en_title, "s1", "Lithuania is a country in Europe.", ""])
    sources = []
    for lang in ("ru", "en"):
        locator = str(tmp_path / f"{lang}-{['Литва', 'Lithuania'][lang == 'en']}.json")
        source_id = canonical_sha256(["source", "wikipedia", "r", locator])
        sources.append(
            {
                "source_id": source_id, "dataset": "wikipedia", "revision": "r",
                "locator": locator, "retrieved_utc": "t", "language": lang,
                "license": "CC", "attribution": "a", "use_ok": True, "send_ok": True,
                "redistribute_ok": True, "reviewer": "lead", "review_ref": "r1",
                "raw_sha256": "0" * 64, "clean_sha256": "0" * 64,
            }
        )
    write_jsonl(tmp_path, "sources.jsonl", sources)
    write_jsonl(
        tmp_path, "split.jsonl",
        [{"group_id": "g1", "split": "pilot", "reserved": False,
          "source_ids": [row["source_id"] for row in sources]}],
    )
    return tmp_path


def test_build_b_tables(tmp_path: Path) -> None:
    root = fixture(tmp_path)
    counts = build_b_tables(
        root / "wiki-curated.jsonl",
        root / "wiki-claims.tsv",
        root / "sources.jsonl",
        root / "split.jsonl",
        root,
        count_tokens=len,
        bins=BINS,
        ru_register=root / "register-ru.jsonl",
        en_register=root / "register-en.jsonl",
    )
    assert counts["qids"] == 1
    assert counts["texts_added"] == 4  # 2 редакции × (source + reference)
    assert counts["tasks_added"] == 2  # EN→RU и RU→EN
    assert counts["claims"] == 3
    texts = [json.loads(line) for line in (root / "texts.jsonl").read_text().splitlines()]
    by_lang = {
        row["language"]: row for row in texts if row["role"] == "reference"
    }
    assert by_lang["ru"]["role"] == "reference"
    assert by_lang["ru"]["sections"][0]["id"] == "s1"
    assert by_lang["ru"]["sections"][1]["end"] == len(by_lang["ru"]["text"])
    tasks = [json.loads(line) for line in (root / "tasks.jsonl").read_text().splitlines()]
    assert {t["language"] for t in tasks} == {"ru", "en"}
    assert all(t["track"] == "B" and t["task"] == "editions" for t in tasks)
    ru_task = next(t for t in tasks if t["language"] == "ru")
    assert ru_task["reference_id"] == by_lang["ru"]["text_id"]
    wiki = [json.loads(line) for line in (root / "wiki.jsonl").read_text().splitlines()]
    assert wiki[0]["qid"] == "Q37"
    assert len(wiki[0]["claims_ru"]) == 2
    assert len(wiki[0]["claims_en"]) == 1
    assert wiki[0]["dependence"] == "independent"
    assert (root / "links.jsonl").read_text() == (root / "wiki.jsonl").read_text()


def test_build_b_tables_cap_and_idempotency(tmp_path: Path) -> None:
    root = fixture(tmp_path)
    first = build_b_tables(
        root / "wiki-curated.jsonl", root / "wiki-claims.tsv",
        root / "sources.jsonl", root / "split.jsonl", root,
        count_tokens=len, bins=BINS,
        ru_register=root / "register-ru.jsonl",
        en_register=root / "register-en.jsonl",
    )
    second = build_b_tables(
        root / "wiki-curated.jsonl", root / "wiki-claims.tsv",
        root / "sources.jsonl", root / "split.jsonl", root,
        count_tokens=len, bins=BINS,
        ru_register=root / "register-ru.jsonl",
        en_register=root / "register-en.jsonl",
    )
    assert second["texts_added"] == 0
    assert second["tasks_added"] == 0
    assert first["trial_qids"] == 1


def test_task_id_formula(tmp_path: Path) -> None:
    root = fixture(tmp_path)
    build_b_tables(
        root / "wiki-curated.jsonl", root / "wiki-claims.tsv",
        root / "sources.jsonl", root / "split.jsonl", root,
        count_tokens=len, bins=BINS,
        ru_register=root / "register-ru.jsonl",
        en_register=root / "register-en.jsonl",
    )
    sources = [json.loads(line) for line in (root / "sources.jsonl").read_text().splitlines()]
    texts = [json.loads(line) for line in (root / "texts.jsonl").read_text().splitlines()]
    tasks = [json.loads(line) for line in (root / "tasks.jsonl").read_text().splitlines()]
    en_task = next(t for t in tasks if t["language"] == "en")
    ru_source = next(s for s in sources if s["language"] == "ru")
    en_reference = next(
        t for t in texts if t["language"] == "en" and t["role"] == "reference"
    )
    expected = canonical_sha256(
        ["task", "B", "en", ru_source["source_id"], en_reference["text_id"]]
    )
    assert en_task["task_id"] == expected
    assert en_reference["sha256"] == sha256_hex(en_reference["text"].encode("utf-8"))
