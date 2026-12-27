"""F1-D15b tests: synthetic corruption of short runtime candidates.

Офлайн: скрипт аугментации импортируется по пути; augmentex тестируется
на детерминизм (посев перед каждым вызовом), выборку по бинам длины —
на объёмы и воспроизводимость, CJK-инъекцию — на частоту.
"""

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


@pytest.fixture(scope="module")
def augment() -> Any:
    spec = importlib.util.spec_from_file_location(
        "f1_augment_summaries", SCRIPTS / "f1_augment_summaries.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_corrupt_row_deterministic(augment: Any) -> None:
    """Один seed + один текст → байт-в-байт одинаковый результат."""
    text = "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris."
    first = augment.corrupt_row(text, seed=7, min_aug=1, max_aug=2, cjk_rate=0.0)
    second = augment.corrupt_row(text, seed=7, min_aug=1, max_aug=2, cjk_rate=0.0)
    assert first == second
    assert first["response"] != text  # правка внесена
    assert first["query"] == text
    assert first["aug"]["seed"] == 7


def test_corrupt_row_word_count_stable(augment: Any) -> None:
    """Опечатки меняют символы, но не число слов (±1 на границах токенизации)."""
    text = "The tower was constructed from 1887 to 1889 as the entrance to the World Fair."
    for seed in range(20):
        out = augment.corrupt_row(text, seed=seed, min_aug=1, max_aug=2, cjk_rate=0.0)
        assert abs(len(out["response"].split()) - len(text.split())) <= 1


def test_cjk_injection_rate(augment: Any) -> None:
    """cjk_rate=1.0 всегда вставляет иероглиф, 0.0 — никогда."""
    text = "A short summary sentence with several words here."
    with_cjk = augment.corrupt_row(text, seed=1, min_aug=0, max_aug=0, cjk_rate=1.0)
    assert augment._CJK_RE.search(with_cjk["response"])
    without = augment.corrupt_row(text, seed=1, min_aug=0, max_aug=0, cjk_rate=0.0)
    assert not augment._CJK_RE.search(without["response"])


def test_select_rows_by_bins(augment: Any) -> None:
    """Выбор по бинам: min(цель, доступно), детерминированно, без повторов."""
    rows = [{"response": "word " * (n % 7 + 3)} for n in range(40)]  # 3-9 слов
    picked = augment.select_rows(rows, {"3-4": 2, "5-6": 3, "10-14": 5}, seed=42)
    assert picked["3-4"] and len(picked["3-4"]) == 2
    assert picked["5-6"] and len(picked["5-6"]) == 3
    assert picked["10-14"] == []  # таких длин нет в пуле
    again = augment.select_rows(rows, {"3-4": 2, "5-6": 3, "10-14": 5}, seed=42)
    assert [r["response"] for r in picked["3-4"]] == [r["response"] for r in again["3-4"]]


def test_run_writes_jsonl(tmp_path: Any, augment: Any) -> None:
    """Прогон по файлу: выход — generation-style JSONL с полями aug."""
    source = tmp_path / "pool.jsonl"
    rows = [
        {"response": "The tower is made of iron and stands in Paris near the river.", "query": "x"}
        for _ in range(12)
    ]
    source.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )
    out = tmp_path / "aug.jsonl"
    augment.run(
        source=source,
        out=out,
        seed=42,
        per_bin={"10-14": 5},
        min_aug=1,
        max_aug=2,
        cjk_rate=0.5,
    )
    lines = [
        json.loads(line)
        for line in out.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(lines) == 5
    assert all("response" in row and "aug" in row for row in lines)
    n_cjk = sum(1 for row in lines if augment._CJK_RE.search(row["response"]))
    assert 0 < n_cjk < len(lines)
    # одинаковые базовые тексты портятся по-разному (соль по позиции)
    assert len({row["response"] for row in lines}) == len(lines)
