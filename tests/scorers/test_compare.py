"""F2 tests: the student-vs-teacher harness (F2 examples 1–6, F2-D2).

Офлайн: без spaCy и учителей — все компоненты стенда тестируются на фейках.
Реальный прогон — в venv обучения (model-маркированный тест и CLI).
"""

import json
from pathlib import Path
from typing import cast

import pytest
from compare import (
    CompareReport,
    evaluate,
    measure_throughput,
    pair_accuracy,
    spearman_rho,
    student_labels,
    teacher_self_agreement,
)
from train.label import bernoulli_labels

from itersum.exceptions import InvalidConfigError


def make_records(n: int = 10) -> list[dict[str, object]]:
    """p растёт от 0.05 до 0.95; скоры студента = p → ρ = 1.0."""
    return [{"text": f"s {i}", "p": 0.05 + 0.9 * i / (n - 1), "label": 0} for i in range(n)]


def scores_of(records: list[dict[str, object]]) -> list[float]:
    return [float(cast(float, record["p"])) for record in records]


def test_pair_accuracy() -> None:
    assert pair_accuracy([1, 0, 1], [1, 0, 1]) == 1.0
    assert pair_accuracy([1, 0, 1], [0, 1, 0]) == 0.0
    assert pair_accuracy([1, 0, 1, 0], [1, 1, 0, 0]) == 0.5
    assert pair_accuracy([], []) == 1.0
    with pytest.raises(InvalidConfigError, match="length"):
        pair_accuracy([1], [1, 0])


def test_student_labels_threshold() -> None:
    assert student_labels([0.5, 0.4999, 0.9, 0.0]) == [1, 0, 1, 0]


def test_teacher_self_agreement() -> None:
    # E[agreement] = p^2 + (1-p)^2 = 0.905 при p=0.95; выборка 2000 → допуск 0.03
    probs = [0.95] * 2000
    agreement = teacher_self_agreement(probs, seed_a=7, seed_b=8)
    assert agreement == pytest.approx(0.905, abs=0.03)
    assert teacher_self_agreement(probs, seed_a=7, seed_b=8) == agreement  # детерминизм
    # p = 0.5 → ожидание 0.5
    assert teacher_self_agreement([0.5] * 4000, seed_a=1, seed_b=2) == pytest.approx(0.5, abs=0.03)


def test_spearman_rho() -> None:
    assert spearman_rho([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]) == pytest.approx(1.0)
    assert spearman_rho([1.0, 2.0, 3.0], [3.0, 2.0, 1.0]) == pytest.approx(-1.0)
    # связи с усреднением рангов: [1,1,2] vs [1,2,2] → ρ = 0.5
    assert spearman_rho([1.0, 1.0, 2.0], [1.0, 2.0, 2.0]) == pytest.approx(0.5)
    # константный вектор → корреляция не определена → 0.0 (задокументировано)
    assert spearman_rho([0.5, 0.5, 0.5], [0.1, 0.2, 0.3]) == 0.0
    with pytest.raises(InvalidConfigError, match="length"):
        spearman_rho([1.0, 2.0], [1.0])


def test_measure_throughput_timing_free() -> None:
    """Фейковый таймер: прогрев бесплатен, измеренный участок — 0.5 с."""
    calls: list[float] = []

    def fake_timer() -> float:
        return calls.pop(0) if calls else 0.0

    def score_fn(texts: list[str]) -> list[float]:
        return [float(len(text)) for text in texts]

    texts = [f"text {i}" for i in range(130)]  # 10 на прогрев, 120 в замер
    calls = [0.0, 0.5]
    throughput = measure_throughput(score_fn, texts, batch_size=64, warmup=10, timer=fake_timer)
    assert throughput == pytest.approx(120 / 0.5 * 60)  # 14400 текстов/мин


def test_measure_throughput_small_sample_caps_warmup() -> None:
    """Маленькая выборка: прогрев ограничен половиной (F2 на ~1k EN-строк)."""
    calls: list[float] = []

    def fake_timer() -> float:
        return calls.pop(0) if calls else 0.0

    def score_fn(texts: list[str]) -> list[float]:
        return [float(len(text)) for text in texts]

    texts = [f"t{i}" for i in range(10)]
    calls = [0.0, 0.5]
    throughput = measure_throughput(score_fn, texts, batch_size=64, warmup=2000, timer=fake_timer)
    assert throughput == pytest.approx(5 / 0.5 * 60)  # 5 на прогрев, 5 в замер
    with pytest.raises(InvalidConfigError, match="at least two"):
        measure_throughput(score_fn, ["один"], batch_size=64, warmup=0, timer=fake_timer)


def test_evaluate_report() -> None:
    records = make_records(100)
    scores = scores_of(records)  # идеально коррелированный студент
    report = evaluate(
        "ru",
        records,
        scores,
        wheel_mb=40.0,
        model_mb=45.0,
        throughput_sent_per_min=25_000.0,
        seed_a=11,
        seed_b=12,
    )
    assert isinstance(report, CompareReport)
    assert report.language == "ru"
    assert report.spearman_rho == pytest.approx(1.0)
    assert report.verdict == "PASS"
    assert report.failed_checks == ()
    assert report.channel == "pypi"
    # точность пар = согласие порога p ≥ 0.5 со свежим сэмплом учителя
    probs = [float(cast(float, record["p"])) for record in records]
    expected = pair_accuracy(student_labels(probs), bernoulli_labels(probs, seed=11))
    assert report.pair_accuracy == pytest.approx(expected)


def test_verdict_boundaries() -> None:
    records = make_records(10)
    scores = scores_of(records)
    # ровно на порогах — PASS
    report = evaluate(
        "en",
        records,
        scores,
        wheel_mb=100.0,
        model_mb=100.0,
        throughput_sent_per_min=15_000.0,
        seed_a=1,
        seed_b=2,
    )
    assert report.verdict == "PASS"
    assert report.channel == "pypi"
    # одно значение ниже порога — FAIL с указанием проверки
    report = evaluate(
        "en",
        records,
        scores,
        wheel_mb=100.0,
        model_mb=100.0,
        throughput_sent_per_min=14_999.0,
        seed_a=1,
        seed_b=2,
    )
    assert report.verdict == "FAIL"
    assert "throughput" in report.failed_checks


def test_channel_by_size() -> None:
    records = make_records(10)
    # канал выбирает размер КОЛЕСА (лимит PyPI — на файл), а не каталога модели
    report = evaluate(
        "en",
        records,
        scores_of(records),
        wheel_mb=41.0,
        model_mb=105.0,
        throughput_sent_per_min=30_000.0,
        seed_a=1,
        seed_b=2,
    )
    assert report.channel == "pypi"
    report = evaluate(
        "en",
        records,
        scores_of(records),
        wheel_mb=150.0,
        model_mb=600.0,
        throughput_sent_per_min=30_000.0,
        seed_a=1,
        seed_b=2,
    )
    assert report.channel == "github"
    assert report.verdict == "PASS"  # качество и throughput прошли


def test_load_acceptance_uses_split_column() -> None:
    """F1-D10: сбалансированный датасет несёт колонку split — берём test."""
    from compare import load_acceptance

    lines = [
        {"text": "a", "p": 0.5, "label": 0, "split": "train"},
        {"text": "b", "p": 0.6, "label": 1, "split": "test"},
        {"text": "c", "p": 0.7, "label": 0, "split": "validation"},
    ]
    path = Path("/tmp/acceptance_split.jsonl")
    path.write_text("".join(json.dumps(record) + "\n" for record in lines), encoding="utf-8")
    acceptance = load_acceptance(path, seed=42)
    assert [record["text"] for record in acceptance] == ["b"]


def test_load_acceptance_falls_back_to_hash_split() -> None:
    """«Сырой» файл разметки без split — хэш-сплит, как раньше."""
    from compare import load_acceptance

    lines = [{"text": f"s {i}", "p": 0.5, "label": i % 2} for i in range(50)]
    path = Path("/tmp/acceptance_raw.jsonl")
    path.write_text("".join(json.dumps(record) + "\n" for record in lines), encoding="utf-8")
    acceptance = load_acceptance(path, seed=42)
    assert 0 < len(acceptance) < 50
    assert all("split" not in record for record in acceptance)


def test_evaluate_length_mismatch() -> None:
    records = make_records(4)
    with pytest.raises(InvalidConfigError, match="length"):
        evaluate(
            "ru",
            records,
            [0.5, 0.5],
            wheel_mb=1.0,
            model_mb=1.0,
            throughput_sent_per_min=30_000.0,
        )
