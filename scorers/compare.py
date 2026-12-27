"""F2: сравнение студента с учителем и ворота публикации (F2-D1, F2-D2).

Метрики на приёмочном сплите (не участвовал ни в обучении, ни в калибровке):
размер колеса и каталога модели (измеряется и отчитывается, F2-D2 — порога
нет), однопоточная пропускная способность (≥ 15 000 текстов/мин, F2-D3),
точность пар порога студента против свежего бернуллиевского сэмпла учителя
(≥ самосогласие учителя − 0.05; обучающие метки никогда не используются) и
ρ Спирмена между P(positive) учителя и калиброванной вероятностью студента
(≥ 0.85). Канал публикации — по размеру: ≤ 100 МБ (лимит PyPI на файл) →
PyPI, иначе GitHub Releases / HF.

CLI: ``python -m compare --language ru --labels ... --model-dir ... --wheel ...``
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from rank_eval import SUMMARY_SOURCES, evaluate_ranking, format_report
from train.label import bernoulli_labels
from train.split import split_records

from itersum.exceptions import InvalidConfigError

THRESHOLDS: dict[str, float] = {
    "throughput": 15_000.0,  # текстов/мин, один поток CPU (F2-D3)
    "pair_margin": 0.05,  # точность пар ≥ самосогласие − 0.05
    "rho": 0.85,  # ρ Спирмена учитель ↔ студент
}
PYPI_FILE_LIMIT_MB = 100.0


@dataclass(frozen=True)
class CompareReport:
    """Числа и вердикт одного сравнения студента с учителем."""

    language: str
    wheel_size_mb: float
    model_size_mb: float
    throughput_sent_per_min: float
    pair_accuracy: float
    teacher_self_agreement: float
    spearman_rho: float
    verdict: str  # "PASS" | "FAIL"
    failed_checks: tuple[str, ...]
    channel: str  # "pypi" | "github" (F2-D2)


def pair_accuracy(predicted: list[int], reference: list[int]) -> float:
    """Доля совпадающих позиций; для пустых векторов — 1.0."""
    if len(predicted) != len(reference):
        raise InvalidConfigError(
            f"compare: vectors must have equal length, got {len(predicted)} and {len(reference)}"
        )
    if not predicted:
        return 1.0
    return sum(a == b for a, b in zip(predicted, reference, strict=True)) / len(predicted)


def student_labels(scores: list[float]) -> list[int]:
    """Порог студента: калиброванная вероятность ≥ 0.5 → acceptable (F2-D1)."""
    return [1 if score >= 0.5 else 0 for score in scores]


def teacher_self_agreement(probs: list[float], seed_a: int, seed_b: int) -> float:
    """Согласие двух независимых бернуллиевских сэмплов учителя (шумовой пол)."""
    return pair_accuracy(bernoulli_labels(probs, seed_a), bernoulli_labels(probs, seed_b))


def _rank(values: list[float]) -> list[float]:
    """Средние ранги с учётом связей (без scipy — портабельность)."""
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    index = 0
    while index < len(order):
        end = index
        while end + 1 < len(order) and values[order[end + 1]] == values[order[index]]:
            end += 1
        average = (index + end) / 2.0 + 1.0
        for position in range(index, end + 1):
            ranks[order[position]] = average
        index = end + 1
    return ranks


def spearman_rho(xs: list[float], ys: list[float]) -> float:
    """ρ Спирмена (Пирсон по средним рангам); константный вектор → 0.0."""
    if len(xs) != len(ys):
        raise InvalidConfigError(
            f"compare: vectors must have equal length, got {len(xs)} and {len(ys)}"
        )
    if not xs:
        raise InvalidConfigError("compare: cannot correlate empty vectors")
    ranks_x = _rank(xs)
    ranks_y = _rank(ys)
    count = len(xs)
    mean_x = sum(ranks_x) / count
    mean_y = sum(ranks_y) / count
    covariance = sum((a - mean_x) * (b - mean_y) for a, b in zip(ranks_x, ranks_y, strict=True))
    variance_x = sum((a - mean_x) ** 2 for a in ranks_x)
    variance_y = sum((b - mean_y) ** 2 for b in ranks_y)
    if variance_x == 0.0 or variance_y == 0.0:
        return 0.0
    return covariance / math.sqrt(variance_x * variance_y)


def _run_batches(
    score_fn: Callable[[list[str]], list[float]], texts: list[str], batch_size: int
) -> None:
    for start in range(0, len(texts), batch_size):
        score_fn(texts[start : start + batch_size])


def measure_throughput(
    score_fn: Callable[[list[str]], list[float]],
    texts: list[str],
    batch_size: int = 64,
    warmup: int = 2000,
    timer: Callable[[], float] = time.perf_counter,
) -> float:
    """Предложений/мин на одном потоке; прогрев исключён, батчи фиксированы."""
    if len(texts) < 2:
        raise InvalidConfigError("compare: at least two texts are required to measure throughput")
    warmup_count = min(warmup, len(texts) // 2)
    timed_texts = texts[warmup_count:]
    if not timed_texts:
        raise InvalidConfigError("compare: nothing left to measure after the warmup")
    if warmup_count:
        _run_batches(score_fn, texts[:warmup_count], batch_size)
    start = timer()
    _run_batches(score_fn, timed_texts, batch_size)
    elapsed = timer() - start
    if elapsed <= 0.0:
        raise InvalidConfigError("compare: zero elapsed time — timer broken")
    return len(timed_texts) / (elapsed / 60.0)


def dir_size_mb(path: Path) -> float:
    """Суммарный размер файлов каталога в МБ (1 048 576 байт)."""
    if not path.is_dir():
        raise InvalidConfigError(f"compare: {path} is not a directory")
    total = sum(entry.stat().st_size for entry in path.rglob("*") if entry.is_file())
    return total / 1_048_576.0


def evaluate(
    language: str,
    records: list[dict[str, object]],
    student_scores: list[float],
    wheel_mb: float,
    model_mb: float,
    throughput_sent_per_min: float,
    seed_a: int = 20261226,
    seed_b: int = 20261227,
) -> CompareReport:
    """Посчитать все метрики и вердикт (F2-D1, F2-D2)."""
    if len(records) != len(student_scores):
        raise InvalidConfigError(
            "compare: records and student scores must have equal length, "
            f"got {len(records)} and {len(student_scores)}"
        )
    if not records:
        raise InvalidConfigError("compare: the acceptance set is empty")
    probs = [float(cast(float, record["p"])) for record in records]
    draw_a = bernoulli_labels(probs, seed_a)
    draw_b = bernoulli_labels(probs, seed_b)
    accuracy = pair_accuracy(student_labels(student_scores), draw_a)
    self_agreement = pair_accuracy(draw_a, draw_b)
    rho = spearman_rho(probs, student_scores)
    failed: list[str] = []
    if throughput_sent_per_min < THRESHOLDS["throughput"]:
        failed.append("throughput")
    if accuracy < self_agreement - THRESHOLDS["pair_margin"]:
        failed.append("pair_accuracy")
    if rho < THRESHOLDS["rho"]:
        failed.append("rho")
    fits_pypi = wheel_mb <= PYPI_FILE_LIMIT_MB
    channel = "pypi" if fits_pypi else "github"
    return CompareReport(
        language=language,
        wheel_size_mb=wheel_mb,
        model_size_mb=model_mb,
        throughput_sent_per_min=throughput_sent_per_min,
        pair_accuracy=accuracy,
        teacher_self_agreement=self_agreement,
        spearman_rho=rho,
        verdict="FAIL" if failed else "PASS",
        failed_checks=tuple(failed),
        channel=channel,
    )


def load_student(language: str, model_dir: Path) -> Any:
    """Загрузить студента из каталога артефактов (модуль колеса по языку)."""
    module = importlib.import_module(f"itersum_scorers_{language}")
    return module.load(data_dir=model_dir)


def load_acceptance(labels_file: Path, seed: int) -> list[dict[str, object]]:
    """Приёмочный сплит (F1-D10): у записей с колонкой ``split`` (сборка
    датасета, включая сбалансированную) берётся ``test``; у «сырого» файла
    разметки сплит назначается хэшем текста (seed, как в датасете)."""
    records = [
        json.loads(line)
        for line in labels_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        raise InvalidConfigError(f"compare: {labels_file} contains no records")
    if all("split" in record for record in records):
        return [record for record in records if record.get("split") == "test"]
    splits = split_records(records, seed, text_of=lambda record: str(record["text"]))
    return list(splits.acceptance)


def _print_rank_diagnostics(
    records: list[dict[str, object]], scores: list[float]
) -> None:
    """Ранговые диагностики F1-D19: печать после основного отчёта.

    Диагностические метрики — не гейты; вердикт PASS/FAIL не меняют.
    """
    teacher_p = [float(cast(float, record["p"])) for record in records]
    is_summary = [str(record.get("source", "")) in SUMMARY_SOURCES for record in records]
    print(format_report(evaluate_ranking(teacher_p, scores, is_summary)))


def _print_report(report: CompareReport) -> None:
    print(f"language:            {report.language}")
    print(f"wheel size:          {report.wheel_size_mb:.1f} MB")
    print(f"model dir size:      {report.model_size_mb:.1f} MB")
    print(f"throughput:          {report.throughput_sent_per_min:.0f} texts/min (F2-D3)")
    print(f"pair accuracy:       {report.pair_accuracy:.4f}")
    print(f"teacher self-agree:  {report.teacher_self_agreement:.4f}")
    print(f"spearman rho:        {report.spearman_rho:.4f}")
    print(f"channel (F2-D2):     {report.channel}")
    tail = f" (failed: {', '.join(report.failed_checks)})" if report.failed_checks else ""
    print(f"verdict:             {report.verdict}{tail}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="F2: student vs teacher comparison")
    parser.add_argument("--language", required=True, choices=["ru", "en"])
    parser.add_argument("--labels", required=True, help="local balanced labels JSONL")
    parser.add_argument(
        "--model-dir",
        required=True,
        help="trained artifacts (model/, calibration.json, metadata.json)",
    )
    parser.add_argument("--wheel", required=True, help="built wheel file")
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--seed-a", type=int, default=20261226)
    parser.add_argument("--seed-b", type=int, default=20261227)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=2000)
    parser.add_argument("--throughput-texts", type=int, default=5000)
    args = parser.parse_args(argv)
    records = load_acceptance(Path(args.labels), args.split_seed)
    student = load_student(args.language, Path(args.model_dir))
    texts = [str(record["text"]) for record in records]
    scores = student.scores(texts)
    sample = texts[: args.throughput_texts]
    throughput = measure_throughput(
        student.scores, sample, batch_size=args.batch_size, warmup=args.warmup
    )
    wheel_path = Path(args.wheel)
    if not wheel_path.is_file():
        raise InvalidConfigError(f"compare: wheel {wheel_path} not found")
    report = evaluate(
        args.language,
        records,
        scores,
        wheel_mb=wheel_path.stat().st_size / 1_048_576.0,
        model_mb=dir_size_mb(Path(args.model_dir)),
        throughput_sent_per_min=throughput,
        seed_a=args.seed_a,
        seed_b=args.seed_b,
    )
    _print_report(report)
    _print_rank_diagnostics(records, scores)
    return 0 if report.verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
