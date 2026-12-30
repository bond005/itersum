"""E7-D6 tests: building the RU paired documents from corpus manifests."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

scripts_dir = Path(__file__).resolve().parents[2] / "scripts"
spec = importlib.util.spec_from_file_location("build_ru_docs", scripts_dir / "build_ru_docs.py")
assert spec and spec.loader
module = importlib.util.module_from_spec(spec)
sys.modules["build_ru_docs"] = module
spec.loader.exec_module(module)


def test_gazeta_documents_use_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sample = tmp_path / "gazeta.jsonl"
    sample.write_text(
        "".join(
            json.dumps(
                {
                    "id": f"u{i}",
                    "text": f"текст {i}",
                    "summary": f"аннотация {i}",
                },
                ensure_ascii=False,
            )
            + "\n"
            for i in range(3)
        ),
        encoding="utf-8",
    )
    documents = module.gazeta_documents(sample, limit=2)
    assert [d["id"] for d in documents] == ["gazeta:u0", "gazeta:u1"]
    assert documents[0]["reference"] == "аннотация 0"


def test_legal_documents_read_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    text = tmp_path / "zk.txt"
    text.write_text("текст закона", encoding="utf-8")
    reference = tmp_path / "final.md"
    reference.write_text("аннотация", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "legal": [
                    {
                        "id": "zk",
                        "path": str(text),
                        "reference_path": str(reference),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    documents = module.legal_documents(manifest)
    assert documents == [{"id": "legal:zk", "text": "текст закона", "reference": "аннотация"}]


def test_fiction_documents_reject_small_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    text = tmp_path / "novel.txt"
    text.write_text("короткий", encoding="utf-8")
    reference = tmp_path / "plot.txt"
    reference.write_text("сюжет", encoding="utf-8")
    manifest = tmp_path / "fiction.json"
    manifest.write_text(
        json.dumps(
            {"documents": [{"id": "n", "path": str(text), "reference_path": str(reference)}]}
        ),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="suspiciously small"):
        module.fiction_documents(manifest)


def test_write_documents_rejects_duplicates(tmp_path: Path) -> None:
    documents = [
        {"id": "gazeta:a", "text": "один", "reference": "р"},
        {"id": "gazeta:a", "text": "два", "reference": "р"},
    ]
    with pytest.raises(SystemExit, match="duplicate"):
        module.write_documents(documents, tmp_path / "docs.jsonl")


def test_write_documents_ok(tmp_path: Path) -> None:
    documents = [{"id": "legal:zk", "text": "текст", "reference": "аннотация"}]
    out = tmp_path / "docs.jsonl"
    module.write_documents(documents, out)
    assert json.loads(out.read_text(encoding="utf-8").strip()) == documents[0]
