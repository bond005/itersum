"""H10-D3a: page_props → QID (wikidata.py)."""

from __future__ import annotations

import gzip
from pathlib import Path

from itersum.evaluation.h10.wikidata import load_page_props, pair_qids


def test_load_page_props(tmp_path: Path) -> None:
    path = tmp_path / "page_props.sql.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(
            "INSERT INTO `page_props` VALUES "
            "(1,'wikibase_item','Q42',NULL),"
            "(2,'wikibase_item','Q7',NULL),"
            "(3,'disambiguation','x',NULL),"
            "(4,'wikibase_item','Q1',NULL);\n"
            "INSERT INTO `page_props` VALUES "
            "(5,'wikibase_item','Q99',NULL),(6,'other','v',NULL);\n"
        )
    qids = load_page_props(path)
    assert qids == {1: "Q42", 2: "Q7", 4: "Q1", 5: "Q99"}


def test_load_page_props_missing_file(tmp_path: Path) -> None:
    import pytest

    from itersum.evaluation.h10.errors import InvalidInputError

    with pytest.raises(InvalidInputError):
        load_page_props(tmp_path / "absent.sql.gz")


def test_pair_qids_intersection_sorted() -> None:
    left = {1: "Q42", 2: "Q7", 3: "Q99"}
    right = {10: "Q7", 20: "Q1", 30: "Q42"}
    assert pair_qids(left, right) == ["Q7", "Q42"]
    assert pair_qids(left, {}) == []
