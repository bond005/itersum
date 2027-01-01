"""H10-D6a: canonical JSON and SHA-256 hashing."""

from __future__ import annotations

import pytest

from itersum.evaluation.h10.canonical import canonical_json, canonical_sha256, sha256_hex


def test_sorted_keys_nested() -> None:
    assert canonical_json({"b": 1, "a": {"z": 0, "y": 1}}) == '{"a":{"y":1,"z":0},"b":1}'


def test_separators_and_no_trailing_lf() -> None:
    text = canonical_json({"a": [1, 2], "b": "x"})
    assert text == '{"a":[1,2],"b":"x"}'
    assert not text.endswith("\n")


def test_ensure_ascii_false() -> None:
    assert canonical_json({"t": "текст"}) == '{"t":"текст"}'


def test_nfc_normalization() -> None:
    assert canonical_json({"t": "e\u0301"}) == '{"t":"\u00e9"}'


def test_non_finite_rejected() -> None:
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            canonical_json({"x": bad})
    with pytest.raises(ValueError):
        canonical_json({"x": [1.0, float("nan")]})


def test_non_string_keys_rejected() -> None:
    with pytest.raises(ValueError):
        canonical_json({1: "x"})


def test_sha256_known_vector() -> None:
    assert (
        sha256_hex(b"")
        == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    )


def test_canonical_sha256_key_order_independent() -> None:
    assert canonical_sha256({"b": 1, "a": 2}) == canonical_sha256({"a": 2, "b": 1})
    assert len(canonical_sha256({"a": 1})) == 64
