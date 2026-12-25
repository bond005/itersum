"""E7 tests: RU corpus manifest validation and the ROUGE self-check."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from itersum.evaluation import ru_corpus
from itersum.exceptions import InvalidConfigError


def manifest_data(legal: list[dict[str, object]] | None = None) -> dict[str, object]:
    return {
        "gazeta_revision": "rev-1",
        "gazeta_ids": [f"gazeta-{i}" for i in range(50)],
        "legal": legal if legal is not None else [],
    }


def legal_doc(index: int) -> dict[str, object]:
    return {
        "id": f"law-{index:02d}",
        "path": f"data/ru-corpus/legal/law-{index:02d}.txt",
        "reference_path": f"data/ru-corpus/annotations/law-{index:02d}.md",
        "source_url": f"https://publication.pravo.gov.ru/document/{index}",
        "retrieved": "2026-12-24",
        "kind": "федеральный закон",
        "rights_note": "официальный текст, без исключительных прав",
        "annotation_ids": [f"ann-{index}a", f"ann-{index}b"],
        "adjudicator": f"ann-{index}c",
    }


def twenty_docs() -> list[dict[str, object]]:
    return [legal_doc(index) for index in range(20)]


def write_manifest(tmp_path: Path, data: dict[str, object]) -> Path:
    path = tmp_path / "ru_manifest.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def test_valid_manifest_loads(tmp_path: Path) -> None:
    manifest = ru_corpus.load_ru_manifest(write_manifest(tmp_path, manifest_data(twenty_docs())))
    assert len(manifest.legal) == 20
    assert len(manifest.gazeta_ids) == 50
    assert manifest.legal[0].annotation_ids == ("ann-0a", "ann-0b")
    assert manifest.legal[0].adjudicator == "ann-0c"


def test_manifest_rejects_duplicate_legal_ids(tmp_path: Path) -> None:
    docs = twenty_docs()
    docs[1] = {**docs[1], "id": "law-00"}
    with pytest.raises(InvalidConfigError, match="duplicate"):
        ru_corpus.load_ru_manifest(write_manifest(tmp_path, manifest_data(docs)))


def test_manifest_rejects_wrong_annotation_count(tmp_path: Path) -> None:
    docs = twenty_docs()
    docs[3] = {**docs[3], "annotation_ids": ["only-one"]}
    with pytest.raises(InvalidConfigError, match="two"):
        ru_corpus.load_ru_manifest(write_manifest(tmp_path, manifest_data(docs)))


def test_manifest_rejects_missing_provenance(tmp_path: Path) -> None:
    docs = twenty_docs()
    docs[5] = {**docs[5], "source_url": ""}
    with pytest.raises(InvalidConfigError, match="source_url"):
        ru_corpus.load_ru_manifest(write_manifest(tmp_path, manifest_data(docs)))


def test_manifest_rejects_wrong_gazeta_sample(tmp_path: Path) -> None:
    data = manifest_data(twenty_docs())
    data["gazeta_ids"] = [f"gazeta-{i}" for i in range(30)]
    with pytest.raises(InvalidConfigError, match="gazeta_ids"):
        ru_corpus.load_ru_manifest(write_manifest(tmp_path, data))


def test_manifest_requires_gazeta_revision(tmp_path: Path) -> None:
    data = manifest_data(twenty_docs())
    data["gazeta_revision"] = None
    with pytest.raises(InvalidConfigError, match="gazeta_revision"):
        ru_corpus.load_ru_manifest(write_manifest(tmp_path, data))


def test_manifest_token_range_check(tmp_path: Path) -> None:
    from itersum.infra.tokens import TokenCounter

    docs = twenty_docs()
    short_path = tmp_path / "short.txt"
    short_path.write_text("короткий документ", encoding="utf-8")
    docs[0] = {**docs[0], "path": str(short_path)}
    with pytest.raises(InvalidConfigError, match=r"\[20000, 80000\]"):
        ru_corpus.load_ru_manifest(
            write_manifest(tmp_path, manifest_data(docs)),
            counter=TokenCounter(model_name="gpt-4o-mini"),
        )


def test_rouge_nonempty_selfcheck(monkeypatch: pytest.MonkeyPatch) -> None:
    import itersum.evaluation.ru_corpus as module

    monkeypatch.setattr(
        module,
        "compute_metrics",
        lambda *args, **kwargs: {"rouge-1": 1.0},
    )
    assert module.rouge_nonempty_selfcheck() == pytest.approx(1.0)


# -- fiction manifest (E7-D3) --


def fiction_doc(index: int) -> dict[str, object]:
    return {
        "id": f"novel-{index:02d}",
        "path": f"data/ru-corpus/fiction/texts/novel-{index:02d}.txt",
        "reference_path": f"data/ru-corpus/fiction/references/novel-{index:02d}.txt",
        "source_url": f"https://ru.wikisource.org/wiki/Роман_{index}",
        "reference_url": f"https://ru.wikipedia.org/wiki/Роман_{index}",
        "retrieved": "2026-12-25",
        "kind": "художественный роман",
        "rights_note": "общественное достояние (автор умер более 70 лет назад)",
    }


def write_fiction_manifest(tmp_path: Path, documents: list[dict[str, object]]) -> Path:
    path = tmp_path / "fiction-manifest.json"
    path.write_text(json.dumps({"documents": documents}, ensure_ascii=False), encoding="utf-8")
    return path


def test_fiction_manifest_round_trip(tmp_path: Path) -> None:
    manifest = ru_corpus.load_fiction_manifest(
        write_fiction_manifest(tmp_path, [fiction_doc(0), fiction_doc(1)])
    )
    assert [doc.id for doc in manifest.documents] == ["novel-00", "novel-01"]
    assert manifest.documents[0].reference_url == "https://ru.wikipedia.org/wiki/Роман_0"
    assert manifest.documents[0].rights_note


def test_fiction_manifest_rejects_duplicate_ids(tmp_path: Path) -> None:
    with pytest.raises(InvalidConfigError, match="duplicate"):
        ru_corpus.load_fiction_manifest(
            write_fiction_manifest(tmp_path, [fiction_doc(0), fiction_doc(0)])
        )


def test_fiction_manifest_rejects_missing_provenance(tmp_path: Path) -> None:
    doc = fiction_doc(0)
    del doc["reference_url"]
    with pytest.raises(InvalidConfigError, match="reference_url"):
        ru_corpus.load_fiction_manifest(write_fiction_manifest(tmp_path, [doc]))


def test_fiction_manifest_rejects_empty(tmp_path: Path) -> None:
    with pytest.raises(InvalidConfigError, match="documents"):
        ru_corpus.load_fiction_manifest(write_fiction_manifest(tmp_path, []))


def test_fiction_manifest_token_minimum(tmp_path: Path) -> None:
    from itersum.infra.tokens import TokenCounter

    docs = [fiction_doc(0)]
    short_path = tmp_path / "short.txt"
    short_path.write_text("короткий текст", encoding="utf-8")
    docs[0] = {**docs[0], "path": str(short_path)}
    with pytest.raises(InvalidConfigError, match="at least 20000"):
        ru_corpus.load_fiction_manifest(
            write_fiction_manifest(tmp_path, docs),
            counter=TokenCounter(model_name="gpt-4o-mini"),
        )


def test_rouge_nonempty_selfcheck_with_real_rouge(tmp_path: Path) -> None:
    pytest.importorskip("rouge_score")
    score = ru_corpus.rouge_nonempty_selfcheck(cache_dir=tmp_path)
    assert score == pytest.approx(1.0)
