"""H9-D5: тесты сборщика и валидатора датасета подбора конфигурации —
права по строкам, хеши, схема, restricted без текстов (офлайн)."""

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
    assert source_of("gazeta-19") == ("IlyaGusev/gazeta", "MIT", True)
    assert source_of("gazeta-h1999") == ("IlyaGusev/gazeta", "MIT", True)
    assert source_of("multinews-1")[2] is False  # restricted
    assert source_of("multinews-h184")[2] is False
    assert source_of("enpara-3")[2] is True  # CoLA — MIT
    assert source_of("enparan-3")[2] is False  # PAWS — restricted (longer prefix)
    assert source_of("ruparan-7")[2] is True  # ru_paraphraser class=-1 — MIT
    assert source_of("quora-9")[2] is False  # QQP — restricted
    assert source_of("quorahn-4")[2] is False
    assert source_of("unknown-doc") is None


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


def _label(s: float | None, f: float | None, h: float | None) -> dict[str, object]:
    return {
        "status": "ok" if h is not None else "missing",
        "s": s,
        "f": f,
        "h": h,
        "n_questions": 2,
        "n_claims": 2,
        "reason": None if h is not None else "no verifiable claims",
        "settings_hash": "abc123",
    }


def _f1(f1: float) -> dict[str, object]:
    return {
        "f1_legacy": f1,
        "f1_gte512_L": f1,
        "f1_gte8192_L": f1,
        "bucket": "<=512",
        "max_side": 12,
    }


def test_collect_rows_joins_and_splits(tmp_path: Path) -> None:
    selection = tmp_path / "h9-selection" / "pairs.jsonl"
    selection.parent.mkdir(parents=True)
    selection.write_text(
        json.dumps(_pair("gazeta-19", "r"), ensure_ascii=False) + "\n"
        + json.dumps(_pair("multinews-1", "r"), ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    holdout = tmp_path / "h9-holdout" / "pairs.jsonl"
    holdout.parent.mkdir(parents=True)
    holdout.write_text(
        json.dumps(_pair("enpara-2", "para"), ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    rows = collect_rows(
        [selection, holdout],
        {
            "glm": {
                ("gazeta-19", "r"): _label(1.0, 1.0, 1.0),
                ("multinews-1", "r"): _label(0.5, 0.5, 0.5),
            },
            "mistral": {("enpara-2", "para"): _label(0.5, 1.0, 2 / 3)},
        },
        {},
    )
    assert len(rows) == 3
    gazeta = next(row for row in rows if row["doc_id"] == "gazeta-19")
    assert gazeta["public"] is True and gazeta["split"] == "selection"
    assert gazeta["h"] == 1.0 and gazeta["s_mistral"] is None
    multinews = next(row for row in rows if row["doc_id"] == "multinews-1")
    assert multinews["public"] is False
    assert multinews["document"] is None  # restricted — без текстов
    assert multinews["cand_sha256"]  # но хеши остаются
    enpara = next(row for row in rows if row["doc_id"] == "enpara-2")
    assert enpara["split"] == "holdout"
    assert enpara["h_mistral"] == pytest.approx(2 / 3)


def test_collect_rows_rejects_unknown_doc(tmp_path: Path) -> None:
    selection = tmp_path / "h9-selection" / "pairs.jsonl"
    selection.parent.mkdir(parents=True)
    selection.write_text(
        json.dumps(_pair("unknown-doc", "r"), ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="no source rule"):
        collect_rows([selection], {"glm": {}, "mistral": {}}, {})


# -- write + validate roundtrip -------------------------------------------------


def test_write_and_validate_roundtrip(tmp_path: Path) -> None:
    # ручная сборка: одна публичная и одна restricted-строка
    pairs = tmp_path / "h9-selection" / "pairs.jsonl"
    pairs.parent.mkdir(parents=True)
    pairs.write_text(
        json.dumps(_pair("gazeta-19", "r", "Книга на столе."), ensure_ascii=False) + "\n"
        + json.dumps(_pair("multinews-1", "r", "A book on the table."), ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    rows = collect_rows(
        [pairs],
        {"glm": {}, "mistral": {}},
        {(tmp_path / "h9-selection"): {}},
    )
    output = tmp_path / "dataset"
    write_dataset(rows, output)
    assert validate(output) == []


def test_validate_catches_restricted_text_leak(tmp_path: Path) -> None:
    pairs = tmp_path / "h9-selection" / "pairs.jsonl"
    pairs.parent.mkdir(parents=True)
    pairs.write_text(
        json.dumps(_pair("multinews-1", "r", "A book on the table."), ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    rows = collect_rows(
        [pairs], {"glm": {}, "mistral": {}}, {(tmp_path / "h9-selection"): {}}
    )
    output = tmp_path / "dataset"
    write_dataset(rows, output)
    # подделать restricted-строку: вписать текст напрямую в parquet
    import pandas as pd  # type: ignore[import-untyped]

    parquet = output / "restricted" / "selection-00000-of-00001.parquet"
    frame = pd.read_parquet(parquet)
    frame["candidate"] = "leaked text"
    frame.to_parquet(parquet, index=False)
    errors = validate(output)
    assert any("restricted" in error and "texts" in error for error in errors)
    assert any("checksum" in error for error in errors)  # хеш файла тоже поехал


def test_validate_catches_hash_mismatch(tmp_path: Path) -> None:
    pairs = tmp_path / "h9-selection" / "pairs.jsonl"
    pairs.parent.mkdir(parents=True)
    pairs.write_text(
        json.dumps(_pair("gazeta-19", "r", "Книга на столе."), ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    rows = collect_rows(
        [pairs], {"glm": {}, "mistral": {}}, {(tmp_path / "h9-selection"): {}}
    )
    output = tmp_path / "dataset"
    write_dataset(rows, output)
    import pandas as pd

    parquet = output / "ru" / "selection-00000-of-00001.parquet"
    frame = pd.read_parquet(parquet)
    frame["candidate"] = "другой текст"
    frame.to_parquet(parquet, index=False)
    errors = validate(output)
    assert any("hash mismatch" in error for error in errors)


def test_validate_rejects_duplicates(tmp_path: Path) -> None:
    pairs = tmp_path / "h9-selection" / "pairs.jsonl"
    pairs.parent.mkdir(parents=True)
    pairs.write_text(
        json.dumps(_pair("gazeta-19", "r"), ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    rows = collect_rows(
        [pairs], {"glm": {}, "mistral": {}}, {(tmp_path / "h9-selection"): {}}
    )
    output = tmp_path / "dataset"
    write_dataset(rows, output)
    # дописать дубль в тот же parquet вручную
    import pandas as pd

    parquet = output / "ru" / "selection-00000-of-00001.parquet"
    frame = pd.read_parquet(parquet)
    frame = pd.concat([frame, frame], ignore_index=True)
    frame.to_parquet(parquet, index=False)
    errors = validate(output)
    assert any("duplicate row" in error for error in errors)
