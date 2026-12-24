"""E4 tests: rescale baseline generation, ordering checks, file hash."""

from __future__ import annotations

import random
import statistics
from pathlib import Path

import pytest

from itersum.evaluation import baselines
from itersum.evaluation.metrics import berts_config_hash


class ScriptedScorer:
    """A scorer returning one scripted F1 vector per score() call."""

    def __init__(self, scripted: list[list[float]]) -> None:
        self._scripted = scripted
        self.calls = 0

    def score(
        self, cands: list[str], refs: list[str], **kwargs: object
    ) -> tuple[object, object, list[float]]:
        assert kwargs.get("verbose") is False
        row = self._scripted[self.calls]
        self.calls += 1
        assert len(row) == len(cands) == len(refs)
        return None, None, list(row)


def sentences(prefix: str, count: int) -> list[str]:
    return [f"{prefix} предложение {i}." for i in range(count)]


def test_generate_baseline_writes_stats_and_metadata(tmp_path: Path) -> None:
    scorer = ScriptedScorer([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]])
    out = tmp_path / "baseline.json"
    baseline = baselines.generate_ru_baseline(
        out,
        sentences("газета", 100),
        sentences("вики", 100),
        n_pairs_per_corpus=3,
        seed=7,
        scorer=scorer,
        generated_at="2026-12-24T00:00:00+00:00",
    )
    loaded = baselines.load_baseline(out)
    scores = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    assert loaded.mean == pytest.approx(statistics.mean(scores))
    assert loaded.std == pytest.approx(statistics.pstdev(scores))
    assert loaded.n_pairs == 6
    assert loaded.seed == 7
    assert loaded.corpora == {"gazeta": 3, "wikipedia": 3}
    assert loaded.config_hash == berts_config_hash(None, "ru")
    assert loaded.generated_at == "2026-12-24T00:00:00+00:00"
    assert loaded == baseline
    assert scorer.calls == 1  # six pairs in one batch


def test_sampling_deterministic_by_seed() -> None:
    corpus = sentences("корпус", 200)
    first = baselines.sample_sentence_pairs(corpus, 50, random.Random(42))
    second = baselines.sample_sentence_pairs(corpus, 50, random.Random(42))
    third = baselines.sample_sentence_pairs(corpus, 50, random.Random(43))
    assert first == second
    assert first != third
    for candidate, reference in first:
        assert candidate in corpus and reference in corpus


def test_control_ordering() -> None:
    ok, mean_identical, mean_paraphrase, mean_unrelated = baselines.check_control_ordering(
        [0.9, 0.8], [0.5, 0.6], [0.1, 0.2]
    )
    assert ok is True
    assert mean_identical == pytest.approx(0.85)
    assert mean_paraphrase == pytest.approx(0.55)
    assert mean_unrelated == pytest.approx(0.15)
    reversed_ok, _, _, _ = baselines.check_control_ordering([0.1], [0.5], [0.9])
    assert reversed_ok is False


def test_consistent_ordering() -> None:
    assert baselines.consistent_ordering((0.9, 0.5, 0.1), (0.8, 0.4, 0.2)) is True
    assert baselines.consistent_ordering((0.9, 0.5, 0.1), (0.2, 0.4, 0.8)) is False
    assert baselines.consistent_ordering((0.9, 0.9, 0.1), (0.8, 0.4, 0.2)) is False


def test_baseline_file_hash_changes(tmp_path: Path) -> None:
    first = tmp_path / "a.json"
    second = tmp_path / "b.json"

    def make_baseline(mean: float) -> baselines.RescaleBaseline:
        return baselines.RescaleBaseline(
            mean=mean,
            std=0.2,
            n_pairs=6,
            seed=7,
            corpora={},
            config_hash="h",
            generated_at="t",
        )

    baselines.save_baseline(first, make_baseline(0.1))
    baselines.save_baseline(second, make_baseline(0.3))
    first_hash = baselines.baseline_file_hash(first)
    assert first_hash != baselines.baseline_file_hash(second)
    assert len(first_hash) == 64


def test_load_baseline_errors(tmp_path: Path) -> None:
    missing = tmp_path / "missing.json"
    with pytest.raises(FileNotFoundError):
        baselines.load_baseline(missing)
    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not json")
    with pytest.raises(ValueError):
        baselines.load_baseline(corrupt)


def test_save_baseline_creates_parent_directories(tmp_path: Path) -> None:
    deep = tmp_path / "nested" / "dir" / "baseline.json"
    baseline = baselines.RescaleBaseline(
        mean=0.1, std=0.2, n_pairs=6, seed=7, corpora={}, config_hash="h", generated_at="t"
    )
    baselines.save_baseline(deep, baseline)
    assert baselines.load_baseline(deep) == baseline


def test_bundled_baseline_path_resolves() -> None:
    # E2 integration: the bundled RU baseline file is the package's data file.
    import itersum.evaluation.metrics as metrics_module

    resolved = metrics_module._resolved_baseline_path(  # noqa: SLF001
        metrics_module.BertsConfig(rescale_with_baseline=True), "ru"
    )
    assert resolved is not None and resolved.endswith("bertscore_baseline_ru.json")
