"""H10-D6a milestone 4: D4a register builders (register).

Офлайн-тесты: разбор MTRAG ``reference.jsonl`` (ANSWERABLE, один эталон,
непустые свидетельства, instruction из последней реплики), права «по умолчанию
запрещено», существование локаторов и прохождение выпущенных строк через
настоящий этап ``sources`` (хеши и исключение ``use_ok=false``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from itersum.evaluation.h10.errors import InvalidInputError


def mtrag_row(
    task_id: str,
    *,
    answerability: Any = None,
    targets: Any = None,
    contexts: Any = None,
    dialogue: Any = None,
) -> dict[str, Any]:
    if answerability is None:
        answerability = ["ANSWERABLE"]
    if targets is None:
        targets = [{"text": "Reference answer."}]
    if contexts is None:
        contexts = [{"document_id": "d1", "text": "Evidence passage."}]
    if dialogue is None:
        dialogue = [
            {"speaker": "USER", "text": "First question."},
            {"speaker": "USER", "text": "The final question?"},
        ]
    return {
        "task_id": task_id,
        "input": dialogue,
        "contexts": contexts,
        "targets": targets,
        "answerability": answerability,
    }


def write_source(tmp_path: Path, rows: list[dict[str, Any]]) -> Path:
    path = tmp_path / "reference.jsonl"
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


def extract(
    tmp_path: Path, rows: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    from itersum.evaluation.h10.register import extract_mtrag

    return extract_mtrag(
        write_source(tmp_path, rows),
        tmp_path / "extracted",
        revision="e0970de1",
        reviewer="lead",
        review_ref="r1",
        retrieved_utc="2027-01-01T00:00:00Z",
    )


def test_mtrag_eligible_rows_built_with_deny_defaults(tmp_path: Path) -> None:
    rows, skipped = extract(tmp_path, [mtrag_row("t1")])
    assert skipped == {}
    assert len(rows) == 1
    row = rows[0]
    assert row["dataset"] == "mtrag"
    assert row["revision"] == "e0970de1"
    assert row["language"] == "en"
    assert row["use_ok"] is False
    assert row["send_ok"] is False
    assert row["redistribute_ok"] is False
    assert Path(row["locator"]).exists()
    extraction = json.loads(Path(row["locator"]).read_text(encoding="utf-8"))
    assert extraction["instruction"] == "The final question?"
    assert extraction["contexts"][0]["text"] == "Evidence passage."


def test_mtrag_filters_ineligible_rows(tmp_path: Path) -> None:
    rows, skipped = extract(
        tmp_path,
        [
            mtrag_row("t1"),
            mtrag_row("t2", answerability=["UNANSWERABLE"]),
            mtrag_row("t3", targets=[]),
            mtrag_row("t4", contexts=[]),
        ],
    )
    assert [row["locator"] for row in rows]
    assert len(rows) == 1
    assert skipped == {
        "not_answerable": 1,
        "not_single_target": 1,
        "no_evidence": 1,
    }


def test_mtrag_rejects_invalid_json(tmp_path: Path) -> None:
    path = write_source(tmp_path, [mtrag_row("t1")])
    path.write_text('{"broken": ', encoding="utf-8")
    with pytest.raises(InvalidInputError, match="invalid JSON"):
        from itersum.evaluation.h10.register import extract_mtrag

        extract_mtrag(
            path,
            tmp_path / "extracted",
            revision="r",
            reviewer="lead",
            review_ref="r1",
            retrieved_utc="2027-01-01T00:00:00Z",
        )


def test_register_rows_pass_sources_stage(tmp_path: Path) -> None:
    rows, _ = extract(tmp_path, [mtrag_row("t1"), mtrag_row("t2")])
    from itersum.evaluation.h10.register import write_register
    from itersum.evaluation.h10.stages import run_sources

    register_path = tmp_path / "register.jsonl"
    write_register(register_path, rows)
    summary = run_sources(register_path, tmp_path, run_id="r1")
    assert summary["rows_in"] == 2
    assert summary["rows_ok"] == 0  # use_ok=false → исключены с причиной
    assert summary["rows_excluded"] == 2
    assert not (tmp_path / "sources.jsonl").exists()
    exclusions = [
        json.loads(line)
        for line in (tmp_path / "exclusions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(exclusions) == 2
    assert all("use not permitted" in row["reason"] for row in exclusions)


def test_register_row_rejects_missing_field(tmp_path: Path) -> None:
    from itersum.evaluation.h10.register import register_row

    with pytest.raises(InvalidInputError):
        register_row(dataset="d", revision="r", locator="l", language="en",
                     license="CC", attribution="a", reviewer="r", review_ref="r1",
                     retrieved_utc="")


def test_mtrag_duplicate_ids_skipped(tmp_path: Path) -> None:
    rows, skipped = extract(tmp_path, [mtrag_row("t1"), mtrag_row("t1")])
    assert len(rows) == 1
    assert skipped == {"duplicate_id": 1}


def test_mtrag_missing_dialogue_skipped(tmp_path: Path) -> None:
    rows, skipped = extract(tmp_path, [mtrag_row("t1", dialogue=[])])
    assert rows == []
    assert skipped == {"no_dialogue": 1}


def test_mtrag_empty_last_question_skipped(tmp_path: Path) -> None:
    rows, skipped = extract(
        tmp_path, [mtrag_row("t1", dialogue=[{"speaker": "USER", "text": "   "}])]
    )
    assert rows == []
    assert skipped == {"no_question": 1}


def test_mtrag_non_dict_last_turn_skipped(tmp_path: Path) -> None:
    rows, skipped = extract(tmp_path, [mtrag_row("t1", dialogue=["plain string"])])
    assert rows == []
    assert skipped == {"no_question": 1}


def test_register_row_carries_optional_fields(tmp_path: Path) -> None:
    from itersum.evaluation.h10.register import register_row

    row = register_row(
        dataset="wiki",
        revision="r",
        locator="unused",
        language="ru",
        license="CC",
        attribution="a",
        reviewer="lead",
        review_ref="r1",
        retrieved_utc="2027-01-01T00:00:00Z",
        qid="Q1",
        page_id="p1",
        topic_id="t1",
    )
    assert row["qid"] == "Q1"
    assert row["page_id"] == "p1"
    assert row["topic_id"] == "t1"
    assert row["use_ok"] is False


def test_mtrag_two_targets_skipped(tmp_path: Path) -> None:
    rows, skipped = extract(
        tmp_path, [mtrag_row("t1", targets=[{"text": "a"}, {"text": "b"}])]
    )
    assert rows == []
    assert skipped == {"not_single_target": 1}


def test_mtrag_excludes_h9_conversations(tmp_path: Path) -> None:
    from itersum.evaluation.h10.register import extract_mtrag

    h9 = tmp_path / "mtrag_tasks.csv"
    h9.write_text(
        "doc_id,split,answerability\n"
        "conv1<::>2,holdout,ANSWERABLE\n"
        "other<::>1,holdout,ANSWERABLE\n",
        encoding="utf-8",
    )
    rows, skipped = extract_mtrag(
        write_source(
            tmp_path,
            [mtrag_row("conv1<::>2"), mtrag_row("conv1<::>3"), mtrag_row("conv2<::>1")],
        ),
        tmp_path / "extracted",
        revision="r",
        reviewer="lead",
        review_ref="r1",
        retrieved_utc="2027-01-01T00:00:00Z",
        exclude_h9=h9,
    )
    assert len(rows) == 1  # диалог conv1 исключён целиком
    assert skipped == {"h9_excluded": 2}


def wiki_dump(tmp_path: Path, pages: list[dict[str, Any]]) -> Path:
    """Собрать мини-дамп страниц-статей в формате Wikimedia XML (bz2)."""
    import bz2

    chunks = ['<mediawiki xmlns="http://www.mediawiki.org/xml/export-0.10/">']
    for page in pages:
        chunks.append("<page>")
        chunks.append(f"<title>{page['title']}</title>")
        chunks.append(f"<ns>{page.get('ns', 0)}</ns>")
        chunks.append(f"<id>{page.get('page_id', 1)}</id>")
        if page.get("redirect"):
            chunks.append(f'<redirect title="{page["redirect"]}" />')
        else:
            chunks.append("<revision>")
            chunks.append(f"<id>{page.get('oldid', 100)}</id>")
            chunks.append("<timestamp>2027-01-01T00:00:00Z</timestamp>")
            chunks.append(
                "<text xml:space=\"preserve\">"
                + page.get("text", "").replace("&", "&amp;").replace("<", "&lt;")
                + "</text>"
            )
            chunks.append("</revision>")
        chunks.append("</page>")
    chunks.append("</mediawiki>")
    path = tmp_path / "wiki-dump.xml.bz2"
    with bz2.open(path, "wt", encoding="utf-8") as handle:
        handle.write("".join(chunks))
    return path


PAGE_TEXT = (
    "'''Example''' is a concept in testing.<ref>citation</ref>\n"
    "== History ==\nIt appeared in 1990 in [[Alpha (place)|Alpha]].\n"
    "== References ==\n{{reflist}}\n"
    "== External links ==\n* [https://example.org site]\n"
    "{{coord|1|2}}\n"
)


def test_wikipedia_extracts_page_with_sections(tmp_path: Path) -> None:
    from itersum.evaluation.h10.register import extract_wikipedia

    dump = wiki_dump(tmp_path, [{"title": "Example", "page_id": 7, "text": PAGE_TEXT}])
    rows, skipped = extract_wikipedia(
        dump,
        tmp_path / "extracted",
        language="en",
        revision="2027-01-01",
        reviewer="lead",
        review_ref="lead decision 2027-01-02",
        retrieved_utc="2027-01-02T00:00:00Z",
        min_chars=50,
    )
    assert len(rows) == 1
    assert skipped == {}
    row = rows[0]
    assert row["dataset"] == "wikipedia"
    assert row["language"] == "en"
    assert row["use_ok"] is True and row["send_ok"] is True and row["redistribute_ok"] is True
    assert row["page_id"] == "7"
    assert "Example" in row["attribution"]
    assert "oldid=100" in row["attribution"]
    extraction = json.loads(Path(row["locator"]).read_text(encoding="utf-8"))
    titles = [section["title"] for section in extraction["sections"]]
    assert titles == ["lead", "History"]  # References/External links опущены
    assert extraction["links"] == ["Alpha (place)"]
    assert extraction["permalink"].endswith("oldid=100")


def test_wikipedia_skips_redirect_disambig_list_and_other_ns(tmp_path: Path) -> None:
    from itersum.evaluation.h10.register import extract_wikipedia

    dump = wiki_dump(
        tmp_path,
        [
            {"title": "Real page", "page_id": 1, "text": PAGE_TEXT},
            {"title": "Redirected", "page_id": 2, "redirect": "Real page"},
            {"title": "Ambiguous (disambiguation)", "page_id": 3, "text": PAGE_TEXT},
            {"title": "List of things", "page_id": 4, "text": PAGE_TEXT},
            {"title": "Talk page", "page_id": 5, "ns": 1, "text": PAGE_TEXT},
            {"title": "Tiny", "page_id": 6, "text": "short"},
        ],
    )
    rows, skipped = extract_wikipedia(
        dump,
        tmp_path / "extracted",
        language="en",
        revision="2027-01-01",
        reviewer="lead",
        review_ref="r1",
        retrieved_utc="2027-01-02T00:00:00Z",
        min_chars=50,
    )
    assert [row["page_id"] for row in rows] == ["1"]
    assert skipped == {
        "namespace": 1,
        "redirect": 1,
        "disambig_or_list": 2,
        "too_short": 1,
    }


def test_wikipedia_qid_mapping_and_cap(tmp_path: Path) -> None:
    from itersum.evaluation.h10.register import extract_wikipedia

    dump = wiki_dump(
        tmp_path,
        [
            {"title": "One", "page_id": 1, "text": PAGE_TEXT},
            {"title": "Two", "page_id": 2, "text": PAGE_TEXT},
        ],
    )
    rows, skipped = extract_wikipedia(
        dump,
        tmp_path / "extracted",
        language="ru",
        revision="2027-01-01",
        reviewer="lead",
        review_ref="r1",
        retrieved_utc="2027-01-02T00:00:00Z",
        min_chars=50,
        max_rows=1,
        qid_by_page_id={1: "Q42"},
    )
    assert len(rows) == 1
    assert rows[0]["qid"] == "Q42"
    assert rows[0]["language"] == "ru"
    assert skipped.get("cap") == 1


def test_wikipedia_invalid_dump_rejected(tmp_path: Path) -> None:
    from itersum.evaluation.h10.register import extract_wikipedia

    bad = tmp_path / "bad.xml.bz2"
    import bz2

    with bz2.open(bad, "wt", encoding="utf-8") as handle:
        handle.write("<mediawiki><page><title>broken")
    with pytest.raises(InvalidInputError):
        extract_wikipedia(
            bad,
            tmp_path / "extracted",
            language="en",
            revision="r",
            reviewer="lead",
            review_ref="r1",
            retrieved_utc="2027-01-02T00:00:00Z",
        )


def write_parquet(tmp_path: Path, rows: list[dict[str, Any]]) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = tmp_path / "hf-en" / "train-00000-of-00001.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({key: [row.get(key) for row in rows] for key in ("id", "url", "title", "text")}),
        path,
    )
    return path.parent


def test_wikipedia_hf_extracts_parquet_rows(tmp_path: Path) -> None:
    from itersum.evaluation.h10.register import extract_wikipedia_hf

    parquet_dir = write_parquet(
        tmp_path,
        [
            {
                "id": "42",
                "url": "https://en.wikipedia.org/wiki/?curid=42",
                "title": "Lithuania",
                "text": "Lithuania is a country. " + ("Text " * 300),
            },
            {
                "id": "43",
                "url": "https://en.wikipedia.org/wiki/?curid=43",
                "title": "Ambiguous (disambiguation)",
                "text": "Text " * 300,
            },
            {
                "id": "44",
                "url": "https://en.wikipedia.org/wiki/?curid=44",
                "title": "Tiny page",
                "text": "short",
            },
        ],
    )
    rows, skipped = extract_wikipedia_hf(
        parquet_dir,
        tmp_path / "extracted",
        language="en",
        revision="20231101",
        reviewer="lead",
        review_ref="lead decision",
        retrieved_utc="2027-01-02T00:00:00Z",
        qid_by_page_id={42: "Q37"},
        min_chars=100,
    )
    assert len(rows) == 1
    assert skipped == {"disambig_or_list": 1, "too_short": 1}
    row = rows[0]
    assert row["qid"] == "Q37"
    assert row["page_id"] == "42"
    assert row["language"] == "en"
    assert row["use_ok"] is True and row["redistribute_ok"] is True
    assert "curid=42" in row["attribution"]
    extraction = json.loads(Path(row["locator"]).read_text(encoding="utf-8"))
    assert extraction["sections"][0]["id"] == "s1"
    assert extraction["permalink"].endswith("curid=42")
    assert extraction["links"] == []


def test_wikipedia_hf_cap_and_missing_dir(tmp_path: Path) -> None:
    import pytest

    from itersum.evaluation.h10.errors import InvalidInputError
    from itersum.evaluation.h10.register import extract_wikipedia_hf

    with pytest.raises(InvalidInputError):
        extract_wikipedia_hf(
            tmp_path / "absent",
            tmp_path / "extracted",
            language="en",
            revision="r",
            reviewer="lead",
            review_ref="r1",
            retrieved_utc="2027-01-02T00:00:00Z",
        )
    parquet_dir = write_parquet(
        tmp_path,
        [
            {
                "id": index,
                "url": f"https://en.wikipedia.org/wiki/?curid={index}",
                "title": f"Page {index}",
                "text": "Text " * 300,
            }
            for index in range(3)
        ],
    )
    rows, skipped = extract_wikipedia_hf(
        parquet_dir,
        tmp_path / "extracted",
        language="en",
        revision="r",
        reviewer="lead",
        review_ref="r1",
        retrieved_utc="2027-01-02T00:00:00Z",
        min_chars=100,
        max_rows=2,
    )
    assert len(rows) == 2
    assert skipped == {"cap": 1}
