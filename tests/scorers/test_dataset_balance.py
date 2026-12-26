"""F1-D10 tests: deterministic input-type balance of the dataset assembly.

Офлайн: сборщик импортируется по пути (скрипт, не модуль пакета); фейковые
записи предложений/саммари, без HF. Проверяется детерминированный сэмпл
1:1 и сохранение композиционных пропорций доли предложений.
"""

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


@pytest.fixture(scope="module")
def make_dataset() -> Any:
    spec = importlib.util.spec_from_file_location("f1_make_dataset", SCRIPTS / "f1_make_dataset.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_sentences(n: int) -> list[dict[str, object]]:
    return [{"text": f"sentence {i}", "source": "wikipedia", "provenance": {}} for i in range(n)]


def make_sentence_labels(n: int) -> list[dict[str, object]]:
    return [{"text": f"sentence {i}", "p": 0.5, "label": i % 2} for i in range(n)]


def make_summary_labels(n: int) -> list[dict[str, object]]:
    return [
        {"text": f"summary {i}", "p": 0.6, "label": i % 2, "source": "summaries"} for i in range(n)
    ]


def test_sample_indices_is_deterministic(make_dataset: Any) -> None:
    first = make_dataset._sample_indices(100, 30, 20261226)
    second = make_dataset._sample_indices(100, 30, 20261226)
    assert first == second
    assert len(first) == 30
    assert first == sorted(first)  # порядок исходного списка сохранён
    assert len(set(first)) == 30
    # другой seed — другой состав
    assert first != make_dataset._sample_indices(100, 30, 20261227)
    # лимит ≥ длины — все индексы
    assert make_dataset._sample_indices(10, 30, 1) == list(range(10))


def test_load_summary_pools_weights(tmp_path: Any, make_dataset: Any) -> None:
    """F1-D15: доли пулов сэмплируются детерминированно; без весов берётся всё."""
    pool_a = tmp_path / "a.jsonl"
    pool_b = tmp_path / "b.jsonl"
    rows_a = [{"text": f"a {i}", "p": 0.6, "label": i % 2} for i in range(10)]
    rows_b = [{"text": f"b {i}", "p": 0.6, "label": i % 2} for i in range(10)]
    pool_a.write_text(
        "\n".join(json.dumps(row) for row in rows_a) + "\n", encoding="utf-8"
    )
    pool_b.write_text(
        "\n".join(json.dumps(row) for row in rows_b) + "\n", encoding="utf-8"
    )

    # без весов — все записи обоих пулов, порядок файлов сохранён
    rows = make_dataset.load_summary_pools([pool_a, pool_b], None, 20261231)
    assert [row["text"] for row in rows] == [row["text"] for row in rows_a + rows_b]

    # вес 0.5 на второй пул — ровно половина строк, детерминированно
    first = make_dataset.load_summary_pools([pool_a, pool_b], [1.0, 0.5], 20261231)
    assert len(first) == 15
    assert all(str(row["text"]).startswith("a ") for row in first[:10])
    kept_b = {row["text"] for row in first[10:]}
    assert kept_b <= {row["text"] for row in rows_b} and len(kept_b) == 5
    second = make_dataset.load_summary_pools([pool_a, pool_b], [1.0, 0.5], 20261231)
    assert [row["text"] for row in first] == [row["text"] for row in second]

    # некорректные веса отклоняются
    with pytest.raises(ValueError):
        make_dataset.load_summary_pools([pool_a], [1.5], 20261231)
    with pytest.raises(ValueError):
        make_dataset.load_summary_pools([pool_a, pool_b], [1.0], 20261231)


def test_assemble_balances_shares_one_to_one(make_dataset: Any) -> None:
    records, counts, shares = make_dataset.assemble_records(
        make_sentence_labels(100),
        make_sentences(100),
        make_summary_labels(20),
        seed=42,
        balance_seed=20261226,
    )
    assert shares == {"sentences": 20, "summaries": 20}
    assert len(records) == 40
    assert sum(counts.values()) == 40
    # без балансировки доли сохраняются целиком
    _, _, full = make_dataset.assemble_records(
        make_sentence_labels(100),
        make_sentences(100),
        make_summary_labels(20),
        seed=42,
    )
    assert full == {"sentences": 100, "summaries": 20}


def test_assemble_summary_heavy_ratio(make_dataset: Any) -> None:
    """F1-D14: sentence_ratio=0.5 → предложений вдвое меньше саммари (2:1)."""
    _, _, shares = make_dataset.assemble_records(
        make_sentence_labels(100),
        make_sentences(100),
        make_summary_labels(20),
        seed=42,
        balance_seed=20261226,
        sentence_ratio=0.5,
    )
    assert shares == {"sentences": 10, "summaries": 20}


def test_assemble_balance_preserves_sentence_composition(make_dataset: Any) -> None:
    """Сэмпл идёт внутри доли: пропорция источников сохраняется приближённо."""
    sentences = make_sentences(100)
    for index, record in enumerate(sentences):
        record["source"] = "wikipedia" if index % 2 == 0 else "llm_summaries"
    records, _, shares = make_dataset.assemble_records(
        make_sentence_labels(100),
        sentences,
        make_summary_labels(20),
        seed=42,
        balance_seed=20261226,
    )
    assert shares == {"sentences": 20, "summaries": 20}
    sentence_sources = [r["source"] for r in records if r["source"] != "summaries"]
    assert len(sentence_sources) == 20
    wiki = sum(1 for source in sentence_sources if source == "wikipedia")
    assert 7 <= wiki <= 13  # ~10 из 20 при пропорции 1:1
