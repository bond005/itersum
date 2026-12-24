"""E4: RU BERTScore rescale baseline (spec v1.4 §7.6, functions 3-4).

Официальные baseline-файлы bert_score не содержат ``ai-forever/ru-en-RoSBERTa``,
поэтому RU-бейзлайн генерируется на 200 000 случайных пар предложений
(100 000 Gazeta + 100 000 русской Википедии) и поставляется вместе с пакетом.
Хеш файла бейзлайна входит в хеш конфигурации E2, поэтому смена бейзлайна
инвалидирует закэшированные скоры.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import statistics
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from itersum.evaluation.metrics import _DEFAULT_MODEL, _load_bert_score, berts_config_hash
from itersum.exceptions import InvalidConfigError

DEFAULT_N_PAIRS_PER_CORPUS = 100_000
DEFAULT_SEED = 42
_BATCH_SIZE = 64


@dataclass(frozen=True)
class RescaleBaseline:
    """Содержимое файла бейзлайна rescale (E4)."""

    mean: float
    std: float
    n_pairs: int
    seed: int
    corpora: dict[str, int]
    config_hash: str
    generated_at: str


def save_baseline(path: str | os.PathLike[str], baseline: RescaleBaseline) -> None:
    """Записать бейзлайн в JSON (формат совместим с ``baseline_path`` bert_score)."""
    baseline_path = Path(path)
    baseline_path.parent.mkdir(parents=True, exist_ok=True)
    baseline_path.write_text(
        json.dumps(asdict(baseline), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def load_baseline(path: str | os.PathLike[str]) -> RescaleBaseline:
    """Прочитать файл бейзлайна; повреждённый файл даёт ``ValueError``."""
    baseline_path = Path(path)
    try:
        data = json.loads(baseline_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise
    except (OSError, ValueError) as exc:
        raise ValueError(f"corrupt baseline file {baseline_path}: {exc}") from exc
    required = ("mean", "std", "n_pairs", "seed", "corpora", "config_hash", "generated_at")
    if not all(key in data for key in required):
        raise ValueError(f"baseline file {baseline_path} is missing fields {required}")
    return RescaleBaseline(
        mean=float(data["mean"]),
        std=float(data["std"]),
        n_pairs=int(data["n_pairs"]),
        seed=int(data["seed"]),
        corpora=dict(data["corpora"]),
        config_hash=str(data["config_hash"]),
        generated_at=str(data["generated_at"]),
    )


def baseline_file_hash(path: str | os.PathLike[str]) -> str:
    """sha256 файла бейзлайна — входит в хеш конфигурации E2 и в отчёты."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sample_sentence_pairs(
    sentences: Sequence[str], n_pairs: int, rng: random.Random
) -> list[tuple[str, str]]:
    """Набрать ``n_pairs`` пар из двух независимо выбранных предложений (E4-D1)."""
    if not sentences:
        raise InvalidConfigError("sentence corpus for the rescale baseline is empty")
    return [(rng.choice(sentences), rng.choice(sentences)) for _ in range(n_pairs)]


def compute_baseline_stats(scores: Sequence[float]) -> tuple[float, float]:
    """Среднее и популяционное стандартное отклонение скоров пар (как в bert_score)."""
    return statistics.mean(scores), statistics.pstdev(scores)


def generate_ru_baseline(
    out_path: str | os.PathLike[str],
    gazeta_sentences: Sequence[str],
    wiki_sentences: Sequence[str],
    n_pairs_per_corpus: int = DEFAULT_N_PAIRS_PER_CORPUS,
    seed: int = DEFAULT_SEED,
    scorer: Any | None = None,
    device: str | None = None,
    generated_at: str | None = None,
) -> RescaleBaseline:
    """Сгенерировать RU-бейзлайн rescale и записать его в ``out_path`` (E4).

    Пары набираются из ``gazeta_sentences`` и ``wiki_sentences`` поровну
    (два независимых случайных предложения на пару); скорятся реальным
    BERTScorer (таблица 9: ru-en-RoSBERTa, слой 20) или переданной заглушкой.
    """
    rng = random.Random(seed)
    pairs = sample_sentence_pairs(gazeta_sentences, n_pairs_per_corpus, rng)
    pairs += sample_sentence_pairs(wiki_sentences, n_pairs_per_corpus, rng)
    if scorer is None:
        model, num_layers = _DEFAULT_MODEL["ru"]
        scorer = _load_bert_score().BERTScorer(
            model_type=model,
            num_layers=num_layers,
            lang="ru",
            device=device,
            rescale_with_baseline=False,
        )
    scores: list[float] = []
    candidates = [candidate for candidate, _ in pairs]
    references = [reference for _, reference in pairs]
    for start in range(0, len(pairs), _BATCH_SIZE):
        _, _, f1 = scorer.score(
            candidates[start : start + _BATCH_SIZE],
            references[start : start + _BATCH_SIZE],
            verbose=False,
            batch_size=_BATCH_SIZE,
        )
        scores.extend(float(value) for value in f1)
    mean, std = compute_baseline_stats(scores)
    baseline = RescaleBaseline(
        mean=mean,
        std=std,
        n_pairs=len(pairs),
        seed=seed,
        corpora={"gazeta": n_pairs_per_corpus, "wikipedia": n_pairs_per_corpus},
        config_hash=berts_config_hash(None, "ru"),
        generated_at=generated_at or datetime.now(timezone.utc).isoformat(),  # noqa: UP017
    )
    save_baseline(out_path, baseline)
    return baseline


def check_control_ordering(
    identical: Sequence[float], paraphrase: Sequence[float], unrelated: Sequence[float]
) -> tuple[bool, float, float, float]:
    """Проверить порядок скоров контрольных пар (E4): identical > paraphrase > unrelated.

    Возвращает (прошёл ли порядок, среднее identical, среднее paraphrase,
    среднее unrelated).
    """
    mean_identical = statistics.mean(identical)
    mean_paraphrase = statistics.mean(paraphrase)
    mean_unrelated = statistics.mean(unrelated)
    return (
        mean_identical > mean_paraphrase > mean_unrelated,
        mean_identical,
        mean_paraphrase,
        mean_unrelated,
    )


def consistent_ordering(
    layer_means_a: Sequence[float], layer_means_b: Sequence[float]
) -> bool:
    """Оба слоя должны независимо давать строго убывающие средние (E4)."""

    def strictly_decreasing(values: Sequence[float]) -> bool:
        return all(a > b for a, b in zip(values, values[1:], strict=False))

    return strictly_decreasing(layer_means_a) and strictly_decreasing(layer_means_b)
