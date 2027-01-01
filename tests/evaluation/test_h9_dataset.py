"""H9-D5: тесты сборщика и валидатора датасета подбора конфигурации —
источники, хеши и схема (офлайн)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


def _load(name: str, path: str) -> object:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_BUILD = _load("h9_build_dataset_script", "scripts/h9_build_dataset.py")
_VALIDATE = _load("h9_validate_dataset_script", "scripts/h9_validate_dataset.py")

source_of = _BUILD.source_of  # type: ignore[attr-defined]
collect_rows = _BUILD.collect_rows  # type: ignore[attr-defined]
write_dataset = _BUILD.write_dataset  # type: ignore[attr-defined]
validate = _VALIDATE.validate  # type: ignore[attr-defined]


# -- права по строкам (longest match first) ----------------------------------


def test_source_rules() -> None:
    assert source_of("gazeta-19")[2] is False
    assert source_of("gazeta-h1999")[2] is False
    assert source_of("multinews-1")[2] is False  # restricted
    assert source_of("multinews-h184")[2] is False
    assert source_of("enpara-3")[2] is True  # CoLA — MIT
    assert source_of("enparan-3")[2] is False  # PAWS — restricted (longer prefix)
    assert source_of("ruparan-7")[2] is True  # ru_paraphraser class=-1 — MIT
    assert source_of("quora-9")[2] is False  # QQP — restricted
    assert source_of("quorahn-4")[2] is False
    assert source_of("unknown-doc") is None


def test_release_scores(tmp_path: Path) -> None:
    pair = _pair("rupara-0", "para")
    scores = tmp_path / "scores.jsonl"
    scores.write_text(json.dumps({**pair, "q_mistral": 0.9, "f1_bge24": 0.78}))
    row = dict(pair)
    _BUILD.attach_scores([row], scores)
    assert row["q_mistral"] == 0.9
    with pytest.raises(ValueError, match="mismatch"):
        _BUILD.attach_scores([_pair("rupara-0", "para", "different")], scores)


def test_public_projection(tmp_path: Path) -> None:
    import pyarrow.parquet as pq

    row = dict(_pair("rupara-0", "para"), q_mistral=0.0, split="selection")
    write_dataset([row], tmp_path)
    table = pq.read_table(next(tmp_path.glob("ru/*.parquet")))
    assert table.column_names == ["reference", "candidate", "q_mistral", "doc_id", "cand_id"]
    assert validate(tmp_path) == []
    for invalid in [None, -0.1, 1.1, float("nan"), 0.43]:
        write_dataset([{**row, "q_mistral": invalid}], tmp_path)
        assert any("q_mistral" in error for error in validate(tmp_path))


# -- сборка строк -------------------------------------------------------------


def _pair(doc_id: str, cand_id: str, text: str = "some text") -> dict[str, object]:
    return {
        "doc_id": doc_id,
        "lang": "ru" if doc_id.startswith(("gazeta", "rupara")) else "en",
        "cand_id": cand_id,
        "system": cand_id,
        "document": text,
        "reference": text,
        "candidate": text,
        "doc_sha256": _BUILD.sha256_text(text),  # type: ignore[attr-defined]
        "ref_sha256": _BUILD.sha256_text(text),  # type: ignore[attr-defined]
        "cand_sha256": _BUILD.sha256_text(text),  # type: ignore[attr-defined]
    }


def test_collect_rows_excludes_restricted(tmp_path: Path) -> None:
    pairs = tmp_path / "pairs.jsonl"
    ids = ["gazeta-19", "multinews-1", "quora-1", "enparan-1", "rupara-0"]
    pairs.write_text("".join(json.dumps(_pair(doc, "para")) + "\n" for doc in ids))
    rows = collect_rows({"selection": pairs})
    assert [(r["doc_id"], r["split"]) for r in rows] == [("rupara-0", "selection")]
    pairs.write_text(json.dumps(_pair("unknown", "para")))
    with pytest.raises(ValueError, match="no source rule"):
        collect_rows({"selection": pairs})


def test_reject_bad_export(tmp_path: Path) -> None:
    row = dict(_pair("rupara-0", "para"), split="selection", q_mistral=1.0)
    write_dataset(
        [
            row,
            row,
            {**row, "doc_id": "gazeta-19", "candidate": ""},
            {**row, "doc_id": "ruparah-0", "split": "holdout"},
        ],
        tmp_path,
    )
    (tmp_path / "checksums.sha256").write_text("")
    errors = validate(tmp_path)
    for expected in ("source", "duplicate", "empty", "shared", "checksum"):
        assert any(expected in error for error in errors)


def test_long_pairs(tmp_path: Path) -> None:
    row = dict(_pair("long-en00", "rewrite"), lang="en_long", split="selection", q_mistral=0.8)
    write_dataset([row], tmp_path)
    assert validate(tmp_path) == []
    for field in ("reference", "candidate"):
        with pytest.raises(ValueError, match="length"):
            _BUILD.check_long_pair({**row, field: "short"}, lambda x: 599 if x == "short" else 600)
    _BUILD.check_long_pair(row, lambda x: 8192)
    row.update(q_glm=0.5, quality=0.65)
    write_dataset([row], tmp_path)
    assert validate(tmp_path) == []
    row["quality"] = 0.8
    write_dataset([row], tmp_path)
    assert any("quality" in e for e in validate(tmp_path))


def test_mtrag_alignment(tmp_path: Path) -> None:
    row = dict(_pair("a" * 32 + "<::>1", "qwen3-8b"), lang="en", split="selection", q_mistral=0.5)
    translated = {**row, "lang": "ru", "candidate": "Ответ", "reference": "Эталон"}
    with pytest.raises(ValueError, match="alignment"):
        _BUILD.align_mtrag([row])
    with pytest.raises(ValueError, match="alignment"):
        _BUILD.align_mtrag([row, {**translated, "split": "holdout"}])
    write_dataset(_BUILD.align_mtrag([row, translated]), tmp_path)
    assert validate(tmp_path) == []
    assert len(list(tmp_path.glob("*_mtrag/*.parquet"))) == 2
    group = [
        {**x, "cand_id": name}
        for x in [row, translated]
        for name in ("qwen3-8b", "meno-lite-0.1-IQ3_M", "gemma-4-E4B-it-Q3_K_M")
    ]
    write_dataset(_BUILD.align_mtrag(group), tmp_path)
    assert validate(tmp_path) == []
    with pytest.raises(ValueError, match="alignment"):
        _BUILD.align_mtrag(group[:-1])


def test_mtrag_repeated_refusal_is_not_reference_leakage(tmp_path: Path) -> None:
    row = dict(
        _pair("a" * 32 + "<::>1", "qwen3-8b"),
        lang="en_mtrag",
        split="selection",
        q_mistral=0.5,
        candidate="I do not know.",
    )
    other = {**row, "split": "holdout", "doc_id": "b" * 32 + "<::>1", "reference": "other"}
    write_dataset([row, other], tmp_path)
    assert validate(tmp_path) == []
    write_dataset([row, {**other, "reference": row["reference"]}], tmp_path)
    assert any("shared" in e for e in validate(tmp_path))


def test_public_release():
    import pandas as pd

    folder = Path("data/h9-dataset/bertscore-text-pairs")
    assert validate(folder) == []
    for config, sizes in {
        "en": (120, 120),
        "ru": (180, 180),
        "en_long": (72, 96),
        "ru_long": (72, 96),
        "en_mtrag": (279, 144),
        "ru_mtrag": (279, 144),
    }.items():
        seen = set()
        for split, size in zip(("selection", "holdout"), sizes, strict=True):
            rows = pd.read_parquet(next((folder / config).glob(split + "-*.parquet")))
            assert len(rows) == size and not rows.isna().any().any()
            groups = set(rows.doc_id.str.split("<::>").str[0])
            assert seen.isdisjoint(groups)
            seen.update(groups)
            if config.endswith(("_long", "_mtrag")):
                assert rows.groupby("doc_id").candidate.nunique().eq(3).all()
                assert rows.groupby("doc_id").reference.nunique().eq(1).all()
