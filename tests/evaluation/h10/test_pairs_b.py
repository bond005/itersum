"""H10-D3a: кандидатные пары B (pairs_b.py)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from itersum.evaluation.h10.pairs_b import build_b_candidates


def write_jsonl(root: Path, name: str, rows: list[dict[str, Any]]) -> Path:
    path = root / name
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


def register_rows(lang: str, pages: list[tuple[str, str, str]]) -> list[dict[str, Any]]:
    rows = []
    for title, page_id, qid in pages:
        rows.append(
            {
                "dataset": "wikipedia",
                "revision": "2026-12-01",
                "locator": str(Path(f"{lang}-{title}.json")),
                "language": lang,
                "license": "CC BY-SA 4.0 and GFDL",
                "attribution": f"Wikipedia contributors, «{title}»",
                "use_ok": True,
                "send_ok": True,
                "redistribute_ok": True,
                "reviewer": "lead",
                "review_ref": "lead decision",
                "retrieved_utc": "2027-01-02T00:00:00Z",
                "page_id": page_id,
                "qid": qid,
            }
        )
    return rows


def extraction(title: str, words: int, links: list[str]) -> str:
    text = ("word " * words).strip()
    return json.dumps(
        {
            "title": title,
            "page_id": "1",
            "oldid": "100",
            "revision_utc": "2027-01-01T00:00:00Z",
            "language": "xx",
            "license": "CC BY-SA 4.0 and GFDL",
            "permalink": "https://example.org",
            "sections": [{"id": "s1", "title": "lead", "text": text}],
            "links": links,
        },
        ensure_ascii=False,
    )


def fake_encoder(vectors: dict[str, list[float]]):
    def encode(titles: Any) -> list[list[float]]:
        return [vectors[str(title)] for title in titles]

    return encode


def test_build_b_candidates(tmp_path: Path) -> None:
    ru_pages = [("Литва", "7", "Q37"), ("Россия", "9", "Q159")]
    en_pages = [("Lithuania", "100", "Q37"), ("Germany", "200", "Q183")]
    for title, _page_id, _qid in ru_pages:
        Path(tmp_path / f"ru-{title}.json").write_text(
            extraction(title, 1000, ["Вильнюс", "Балтия"]), encoding="utf-8"
        )
    for title, _page_id, _qid in en_pages:
        Path(tmp_path / f"en-{title}.json").write_text(
            extraction(title, 500, ["Vilnius", "Baltic"]), encoding="utf-8"
        )
    ru_reg = write_jsonl(
        tmp_path, "ru.jsonl",
        [
            dict(row, locator=str(tmp_path / f"ru-{title}.json"))
            for row, (title, _pid, _qid) in zip(
                register_rows("ru", ru_pages), ru_pages, strict=True
            )
        ],
    )
    en_reg = write_jsonl(
        tmp_path, "en.jsonl",
        [
            dict(row, locator=str(tmp_path / f"en-{title}.json"))
            for row, (title, _pid, _qid) in zip(
                register_rows("en", en_pages), en_pages, strict=True
            )
        ],
    )
    out = tmp_path / "candidates.jsonl"
    counts = build_b_candidates(
        ru_reg, en_reg, out,
        encode=fake_encoder({"Литва": [1.0, 0.0], "Lithuania": [0.9, 0.1]}),
    )
    assert counts == {"qids": 1, "pairs": 1}
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert rows[0]["qid"] == "Q37"
    assert rows[0]["ru_title"] == "Литва"
    assert rows[0]["en_title"] == "Lithuania"
    assert rows[0]["ru_words"] == 1000
    assert rows[0]["en_words"] == 500
    assert abs(rows[0]["d"] - 0.693147) < 1e-4
    assert rows[0]["ru_paragraphs"] == 1
    assert rows[0]["title_similarity"] > 0.9


def test_metrics_number_overlap_and_paragraphs(tmp_path: Path) -> None:
    Path(tmp_path / "ru-Литва.json").write_text(
        extraction("Литва", 100, ["x"]) + "\n",
        encoding="utf-8",
    )
    Path(tmp_path / "en-Lithuania.json").write_text(
        json.dumps(
            {
                "title": "Lithuania",
                "sections": [
                    {"id": "s1", "title": "lead", "text": "Founded in 1253."},
                    {"id": "s2", "title": "History", "text": "Area 65300 km2."},
                ],
                "links": [],
            }
        ),
        encoding="utf-8",
    )
    ru_reg = write_jsonl(
        tmp_path, "ru.jsonl",
        [dict(register_rows("ru", [("Литва", "7", "Q37")])[0],
              locator=str(tmp_path / "ru-Литва.json"))],
    )
    en_reg = write_jsonl(
        tmp_path, "en.jsonl",
        [dict(register_rows("en", [("Lithuania", "1", "Q37")])[0],
              locator=str(tmp_path / "en-Lithuania.json"))],
    )
    out = tmp_path / "candidates.jsonl"
    build_b_candidates(
        ru_reg, en_reg, out,
        encode=fake_encoder({"Литва": [1.0, 0.0], "Lithuania": [1.0, 0.0]}),
    )
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert rows[0]["ru_paragraphs"] == 1
    assert rows[0]["en_paragraphs"] == 2
    assert rows[0]["number_overlap"] == 0.0  # 1253/65300 не пересекаются


def test_skips_zero_word_editions(tmp_path: Path) -> None:
    for lang, title, words in (("ru", "Литва", 100), ("en", "Lithuania", 0)):
        Path(tmp_path / f"{lang}-{title}.json").write_text(
            extraction(title, words, []), encoding="utf-8"
        )
    ru_reg = write_jsonl(
        tmp_path, "ru.jsonl",
        [dict(register_rows("ru", [("Литва", "7", "Q37")])[0],
              locator=str(tmp_path / "ru-Литва.json"))],
    )
    en_reg = write_jsonl(
        tmp_path, "en.jsonl",
        [dict(register_rows("en", [("Lithuania", "1", "Q37")])[0],
              locator=str(tmp_path / "en-Lithuania.json"))],
    )
    counts = build_b_candidates(
        ru_reg, en_reg, tmp_path / "candidates.jsonl",
        encode=fake_encoder({}),
    )
    assert counts == {"qids": 1, "pairs": 0}
