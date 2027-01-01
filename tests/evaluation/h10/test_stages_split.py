"""H10-D6a milestone 2: split stage (sources/texts → split.jsonl)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from itersum.evaluation.h10.canonical import canonical_sha256
from itersum.evaluation.h10.errors import IntegrityError, InvalidInputError
from itersum.evaluation.h10.stages import assign_split, fill_quotas, run_split


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def source_row(
    tmp_path: Path,
    sid: str,
    words: str,
    *,
    qid: str | None = None,
    topic_id: str | None = None,
    clean_sha256: str | None = None,
) -> dict[str, object]:
    locator = tmp_path / f"{sid}.txt"
    locator.write_text(words, encoding="utf-8")
    return {
        "source_id": sid,
        "dataset": "wiki",
        "revision": "r1",
        "locator": str(locator),
        "retrieved_utc": "2027-01-01T00:00:00Z",
        "language": "ru",
        "license": "CC BY-SA 4.0",
        "attribution": "Wikipedia",
        "use_ok": True,
        "send_ok": True,
        "redistribute_ok": True,
        "reviewer": "curator",
        "review_ref": "r1",
        "raw_sha256": "0" * 64,
        "clean_sha256": clean_sha256 if clean_sha256 is not None else sha256(words),
        "qid": qid,
        "topic_id": topic_id,
    }


def write_sources(tmp_path: Path, rows: list[dict[str, object]]) -> Path:
    path = tmp_path / "sources.jsonl"
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


def write_texts(tmp_path: Path, rows: list[dict[str, object]]) -> Path:
    path = tmp_path / "texts.jsonl"
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


def read_jsonl(path: Path) -> list[dict[str, object]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def test_same_qid_merges_and_assigns_by_u_hash(tmp_path: Path) -> None:
    rows = [
        source_row(tmp_path, "s1", "alpha beta gamma", qid="Q1"),
        source_row(tmp_path, "s2", "delta epsilon", qid="Q1"),
    ]
    summary = run_split(write_sources(tmp_path, rows), tmp_path, run_id="r1")
    splits = read_jsonl(tmp_path / "split.jsonl")
    assert summary["groups"] == 1
    assert len(splits) == 1
    row = splits[0]
    assert row["source_ids"] == ["s1", "s2"]
    assert row["group_id"] == canonical_sha256(["s1", "s2"])
    assert row["split"] == assign_split(str(row["group_id"]), reserved=False)
    assert row["reserved"] is False


def test_same_topic_merges(tmp_path: Path) -> None:
    rows = [
        source_row(tmp_path, "s1", "alpha", topic_id="T1"),
        source_row(tmp_path, "s2", "beta", topic_id="T1"),
    ]
    run_split(write_sources(tmp_path, rows), tmp_path, run_id="r1")
    splits = read_jsonl(tmp_path / "split.jsonl")
    assert len(splits) == 1
    assert splits[0]["source_ids"] == ["s1", "s2"]


def test_exact_hash_merges(tmp_path: Path) -> None:
    rows = [
        source_row(tmp_path, "s1", "same text", clean_sha256="a" * 64),
        source_row(tmp_path, "s2", "other text", clean_sha256="a" * 64),
    ]
    run_split(write_sources(tmp_path, rows), tmp_path, run_id="r1")
    splits = read_jsonl(tmp_path / "split.jsonl")
    assert len(splits) == 1


def _common_words(n_common: int, n_extra: int) -> tuple[str, str]:
    common = [f"w{i}" for i in range(n_common)]
    left = [*common, *[f"l{i}" for i in range(n_extra)]]
    right = [*common, *[f"r{i}" for i in range(n_extra)]]
    return " ".join(left), " ".join(right)


def test_fivegram_jaccard_merges_long_similar_texts(tmp_path: Path) -> None:
    left, right = _common_words(60, 4)
    rows = [
        source_row(tmp_path, "s1", left),
        source_row(tmp_path, "s2", right),
    ]
    run_split(write_sources(tmp_path, rows), tmp_path, run_id="r1")
    splits = read_jsonl(tmp_path / "split.jsonl")
    assert len(splits) == 1


def test_fivegram_jaccard_does_not_merge_dissimilar(tmp_path: Path) -> None:
    left, right = _common_words(20, 40)
    rows = [
        source_row(tmp_path, "s1", left),
        source_row(tmp_path, "s2", right),
    ]
    run_split(write_sources(tmp_path, rows), tmp_path, run_id="r1")
    splits = read_jsonl(tmp_path / "split.jsonl")
    assert len(splits) == 2


def test_short_texts_are_not_merged_by_jaccard(tmp_path: Path) -> None:
    rows = [
        source_row(tmp_path, "s1", "a b c d e f g h i j"),
        source_row(tmp_path, "s2", "a b c d e f g h i k"),
    ]
    run_split(write_sources(tmp_path, rows), tmp_path, run_id="r1")
    splits = read_jsonl(tmp_path / "split.jsonl")
    assert len(splits) == 2


def test_reserved_topic_goes_to_test(tmp_path: Path) -> None:
    rows = [source_row(tmp_path, "s1", "alpha", qid="Q9", topic_id="Tres")]
    run_split(
        write_sources(tmp_path, rows),
        tmp_path,
        run_id="r1",
        reserved_topics=frozenset({"Tres"}),
    )
    splits = read_jsonl(tmp_path / "split.jsonl")
    assert splits[0]["split"] == "test"
    assert splits[0]["reserved"] is True


def test_reserved_and_free_topics_conflict(tmp_path: Path) -> None:
    rows = [
        source_row(tmp_path, "s1", "alpha", qid="Q1", topic_id="Tres"),
        source_row(tmp_path, "s2", "beta", qid="Q1", topic_id="Tfree"),
    ]
    with pytest.raises(IntegrityError):
        run_split(
            write_sources(tmp_path, rows),
            tmp_path,
            run_id="r1",
            reserved_topics=frozenset({"Tres"}),
        )


def test_pilot_phase_keeps_everything_in_pilot(tmp_path: Path) -> None:
    rows = [
        source_row(tmp_path, "s1", "alpha", qid="Q1"),
        source_row(tmp_path, "s2", "beta", qid="Q2"),
    ]
    run_split(write_sources(tmp_path, rows), tmp_path, run_id="r1", phase="pilot")
    splits = read_jsonl(tmp_path / "split.jsonl")
    assert len(splits) == 2
    assert {row["split"] for row in splits} == {"pilot"}


def test_repeated_section_id_is_integrity_failure(tmp_path: Path) -> None:
    sources = [source_row(tmp_path, "s1", "alpha")]
    texts: list[dict[str, object]] = [
        {
            "text_id": "t1",
            "source_ids": ["s1"],
            "language": "ru",
            "role": "reference",
            "text": "ref",
            "sha256": sha256("ref"),
            "sections": [
                {"id": "sec1", "start": 0, "end": 1},
                {"id": "sec1", "start": 1, "end": 2},
            ],
            "lengths": {},
        }
    ]
    with pytest.raises(IntegrityError):
        run_split(
            write_sources(tmp_path, sources),
            tmp_path,
            run_id="r1",
            texts=write_texts(tmp_path, texts),
        )


def test_missing_source_foreign_key_is_integrity_failure(tmp_path: Path) -> None:
    sources = [source_row(tmp_path, "s1", "alpha")]
    texts: list[dict[str, object]] = [
        {
            "text_id": "t1",
            "source_ids": ["s1", "absent"],
            "language": "ru",
            "role": "reference",
            "text": "ref",
            "sha256": sha256("ref"),
            "sections": [],
            "lengths": {},
        }
    ]
    with pytest.raises(IntegrityError):
        run_split(
            write_sources(tmp_path, sources),
            tmp_path,
            run_id="r1",
            texts=write_texts(tmp_path, texts),
        )


def test_split_is_immutable(tmp_path: Path) -> None:
    rows = [source_row(tmp_path, "s1", "alpha", qid="Q1")]
    run_split(write_sources(tmp_path, rows), tmp_path, run_id="r1")
    first = (tmp_path / "split.jsonl").read_bytes()
    run_split(write_sources(tmp_path, rows), tmp_path, run_id="r1")
    assert (tmp_path / "split.jsonl").read_bytes() == first
    (tmp_path / "split.jsonl").write_text(
        '{"group_id":"x","split":"development","reserved":false,"source_ids":["s1"]}\n',
        encoding="utf-8",
    )
    with pytest.raises(IntegrityError):
        run_split(write_sources(tmp_path, rows), tmp_path, run_id="r1")


def test_unknown_source_field_rejected(tmp_path: Path) -> None:
    row = source_row(tmp_path, "s1", "alpha")
    row["extra"] = "nope"
    with pytest.raises(InvalidInputError):
        run_split(write_sources(tmp_path, [row]), tmp_path, run_id="r1")


def test_assign_split_buckets() -> None:
    assert assign_split("g1", reserved=False) in ("development", "validation", "test")
    u = int(sha256("42:g1"), 16) % 100
    expected = "development" if u < 50 else "validation" if u < 70 else "test"
    assert assign_split("g1", reserved=False) == expected
    assert assign_split("g1", reserved=True) == "test"


def test_fill_quotas_hash_order_no_duplicates(tmp_path: Path) -> None:
    pool = ["z", "a", "m", "b"]
    picked = fill_quotas({"development": 2, "test": 1}, pool)
    assert picked == {"development": ["a", "b"], "test": ["m"]}


def test_fill_quotas_shortfall_documented(tmp_path: Path) -> None:
    picked = fill_quotas({"development": 3}, ["a"])
    assert picked == {"development": ["a"]}


def test_split_with_texts_validates_references_and_sections(tmp_path: Path) -> None:
    sources = write_sources(tmp_path, [source_row(tmp_path, "s1", "Source words")])
    texts = write_texts(
        tmp_path,
        [
            {
                "text_id": "ref1",
                "source_ids": ["s1"],
                "language": "ru",
                "role": "reference",
                "text": "Long reference text with at least fifty words to allow merging",
                "sha256": "0" * 64,
                "sections": [{"id": "a", "start": 0, "end": 5}],
                "lengths": {},
            }
        ],
    )
    summary = run_split(sources, tmp_path, run_id="r1", texts=texts)
    assert summary["groups"] == 1
    assert summary["development"] == 1


def test_split_with_texts_rejects_unknown_source(tmp_path: Path) -> None:
    sources = write_sources(tmp_path, [source_row(tmp_path, "s1", "Source words")])
    texts = write_texts(
        tmp_path,
        [
            {
                "text_id": "ref1",
                "source_ids": ["unknown-source"],
                "language": "ru",
                "role": "reference",
                "text": "Reference text.",
                "sha256": "0" * 64,
                "sections": [],
                "lengths": {},
            }
        ],
    )
    with pytest.raises(IntegrityError, match="unknown source"):
        run_split(sources, tmp_path, run_id="r1", texts=texts)


def test_split_with_texts_rejects_repeated_section_ids(tmp_path: Path) -> None:
    sources = write_sources(tmp_path, [source_row(tmp_path, "s1", "Source words")])
    texts = write_texts(
        tmp_path,
        [
            {
                "text_id": "ref1",
                "source_ids": ["s1"],
                "language": "ru",
                "role": "reference",
                "text": "Reference text.",
                "sha256": "0" * 64,
                "sections": [
                    {"id": "a", "start": 0, "end": 5},
                    {"id": "a", "start": 6, "end": 9},
                ],
                "lengths": {},
            }
        ],
    )
    with pytest.raises(IntegrityError, match="repeated section"):
        run_split(sources, tmp_path, run_id="r1", texts=texts)
