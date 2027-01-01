"""H10-D6a milestone 2: sources stage (register → sources + exclusions)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from itersum.evaluation.h10.errors import InvalidInputError
from itersum.evaluation.h10.stages import REGISTER_FIELDS, run_sources


def register_row(tmp_path: Path, text: str, **overrides: object) -> dict[str, object]:
    locator = tmp_path / (sha256(text)[:12] + ".txt")
    locator.write_bytes(text.encode("utf-8"))
    row: dict[str, object] = dict(
        locator=str(locator),
        dataset="wiki",
        revision="2027-01-01",
        language="ru",
        license="CC BY-SA 4.0",
        attribution="Wikipedia contributors",
        use_ok=True,
        send_ok=True,
        redistribute_ok=True,
        reviewer="curator",
        review_ref="r1",
        retrieved_utc="2027-01-01T00:00:00Z",
        qid="Q1",
    )
    row.update(overrides)
    return row


def write_register(tmp_path: Path, rows: list[dict[str, object]]) -> Path:
    path = tmp_path / "register.jsonl"
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


def read_jsonl(path: Path) -> list[dict[str, object]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_ok_row_hashes_and_stable_id(tmp_path: Path) -> None:
    text = "Line one.\nLine two."
    row = register_row(tmp_path, text)
    summary = run_sources(write_register(tmp_path, [row]), tmp_path, run_id="r1")
    sources = read_jsonl(tmp_path / "sources.jsonl")
    assert summary == {
        "rows_in": 1,
        "rows_ok": 1,
        "rows_excluded": 0,
        "rows_failed": 0,
        "rows_pending": 0,
    }
    assert len(sources) == 1
    out = sources[0]
    assert out["raw_sha256"] == sha256(text)
    assert out["clean_sha256"] == sha256("Line one.\nLine two.")
    source_id = out["source_id"]
    assert isinstance(source_id, str)
    assert len(source_id) == 64 and all(c in "0123456789abcdef" for c in source_id)
    assert out["language"] == "ru"
    assert out["use_ok"] is True
    assert not (tmp_path / "exclusions.jsonl").exists()


def test_normalization_crlf_cr_nfc_outer_trim(tmp_path: Path) -> None:
    crlf = register_row(tmp_path, "A\r\nB")
    cr = register_row(tmp_path, "A\rB")
    composed = register_row(tmp_path, "\n  Caf\u00e9  \n")
    summary = run_sources(write_register(tmp_path, [crlf, cr, composed]), tmp_path, run_id="r1")
    sources = read_jsonl(tmp_path / "sources.jsonl")
    assert summary["rows_ok"] == 3
    assert sources[0]["clean_sha256"] == sha256("A\nB")
    assert sources[1]["clean_sha256"] == sha256("A\nB")
    assert sources[2]["clean_sha256"] == sha256("Caf\u00e9")


def test_use_not_permitted_is_excluded_with_reason(tmp_path: Path) -> None:
    row = register_row(tmp_path, "secret", use_ok=False)
    summary = run_sources(write_register(tmp_path, [row]), tmp_path, run_id="r1")
    assert summary["rows_excluded"] == 1
    assert not (tmp_path / "sources.jsonl").exists()
    exclusions = read_jsonl(tmp_path / "exclusions.jsonl")
    assert len(exclusions) == 1
    assert exclusions[0]["stage"] == "sources"
    assert exclusions[0]["reason"] == "use not permitted"


def test_missing_locator_file_is_failed(tmp_path: Path) -> None:
    row = register_row(tmp_path, "x", locator=str(tmp_path / "absent.txt"))
    (tmp_path / "absent.txt").unlink(missing_ok=True)
    summary = run_sources(write_register(tmp_path, [row]), tmp_path, run_id="r1")
    assert summary["rows_failed"] == 1
    exclusions = read_jsonl(tmp_path / "exclusions.jsonl")
    assert exclusions[0]["reason"] == "locator not found"


def test_undecodable_bytes_are_failed(tmp_path: Path) -> None:
    locator = tmp_path / "bad.txt"
    locator.write_bytes(b"\xff\xfe\x00bad")
    row = register_row(tmp_path, "x", locator=str(locator))
    summary = run_sources(write_register(tmp_path, [row]), tmp_path, run_id="r1")
    assert summary["rows_failed"] == 1
    exclusions = read_jsonl(tmp_path / "exclusions.jsonl")
    assert exclusions[0]["reason"] == "undecodable UTF-8"


def test_send_and_redistribute_flags_carried(tmp_path: Path) -> None:
    row = register_row(tmp_path, "text", send_ok=False, redistribute_ok=False)
    summary = run_sources(write_register(tmp_path, [row]), tmp_path, run_id="r1")
    sources = read_jsonl(tmp_path / "sources.jsonl")
    assert summary["rows_ok"] == 1
    assert sources[0]["send_ok"] is False
    assert sources[0]["redistribute_ok"] is False


def test_unknown_field_rejected(tmp_path: Path) -> None:
    row = register_row(tmp_path, "x", extra="nope")
    with pytest.raises(InvalidInputError):
        run_sources(write_register(tmp_path, [row]), tmp_path, run_id="r1")


def test_duplicate_locator_rejected(tmp_path: Path) -> None:
    row = register_row(tmp_path, "x")
    with pytest.raises(InvalidInputError):
        run_sources(write_register(tmp_path, [row, dict(row)]), tmp_path, run_id="r1")


def test_non_boolean_permission_rejected(tmp_path: Path) -> None:
    row = register_row(tmp_path, "x", use_ok="yes")
    with pytest.raises(InvalidInputError):
        run_sources(write_register(tmp_path, [row]), tmp_path, run_id="r1")


def test_missing_attribution_rejected(tmp_path: Path) -> None:
    row = register_row(tmp_path, "x", attribution="")
    with pytest.raises(InvalidInputError):
        run_sources(write_register(tmp_path, [row]), tmp_path, run_id="r1")


def test_missing_license_rejected(tmp_path: Path) -> None:
    row = register_row(tmp_path, "x", license="")
    with pytest.raises(InvalidInputError):
        run_sources(write_register(tmp_path, [row]), tmp_path, run_id="r1")


def test_unparseable_retrieved_utc_rejected(tmp_path: Path) -> None:
    row = register_row(tmp_path, "x", retrieved_utc="not-a-date")
    with pytest.raises(InvalidInputError):
        run_sources(write_register(tmp_path, [row]), tmp_path, run_id="r1")


def test_register_field_contract_matches_spec(tmp_path: Path) -> None:
    assert REGISTER_FIELDS == (
        "locator",
        "dataset",
        "revision",
        "language",
        "license",
        "attribution",
        "use_ok",
        "send_ok",
        "redistribute_ok",
        "reviewer",
        "review_ref",
        "retrieved_utc",
        "page_id",
        "qid",
        "parent_ids",
        "domain",
        "topic_id",
    )


def test_events_record_counts(tmp_path: Path) -> None:
    ok_row = register_row(tmp_path, "fine")
    bad_row = register_row(tmp_path, "x", use_ok=False)
    run_sources(write_register(tmp_path, [ok_row, bad_row]), tmp_path, run_id="r1")
    events = read_jsonl(tmp_path / "events.jsonl")
    kinds = [row["kind"] for row in events]
    assert kinds[0] == "start"
    assert kinds[-1] == "exit"
    exit_row = events[-1]
    assert exit_row["rows_in"] == 2
    assert exit_row["rows_ok"] == 1
    assert exit_row["rows_excluded"] == 1
    assert exit_row["rows_failed"] == 0
    assert exit_row["rows_pending"] == 0
