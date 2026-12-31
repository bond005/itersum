"""D4 tests: composite scoring — normalization, weights, winner, I4, guards."""

import importlib.util

import pytest

from itersum.config import ClientConfig, ScoringConfig, SummarizerConfig
from itersum.exceptions import InvalidConfigError
from itersum.scoring.composite import CompositeScorer, _minmax, _ProxyReadability


def make_config(**overrides: object) -> SummarizerConfig:
    values: dict[str, object] = {
        "max_input_tokens": 4096,
        "client": ClientConfig(model="gpt-4o-mini"),
        "n_candidates": 1,
        "n_candidates_final": 1,
    }
    values.update(overrides)
    return SummarizerConfig(**values)  # type: ignore[arg-type]


class FakeMetricScorer:
    def __init__(self, scores: list[float]) -> None:
        self._scores = scores
        self.calls = 0
        self.texts: list[str] = []

    async def score(self, text: str) -> float:
        self.calls += 1
        self.texts.append(text)
        return self._scores[len(self.texts) - 1]


class TestMinMax:
    def test_normalization(self) -> None:
        assert _minmax([0.2, 0.6, 0.8]) == pytest.approx([0.0, 2 / 3, 1.0])

    def test_zero_range_is_neutral(self) -> None:
        assert _minmax([0.5, 0.5]) == [0.5, 0.5]

    def test_single_value_is_neutral(self) -> None:
        assert _minmax([0.7]) == [0.5]


class TestCompositeScorer:
    async def test_weights_and_normalization(self) -> None:
        config = make_config(weights=(0.6, 0.4))
        grammar = FakeMetricScorer([0.2, 0.8])
        readability = FakeMetricScorer([0.4, 0.4])
        scorer = CompositeScorer(config, "en", grammar, readability)
        results = await scorer.score_batch(["a", "b"])
        norm_g = [0.0, 1.0]
        norm_r = [0.5, 0.5]  # zero range
        assert results[0] == pytest.approx((0.2, 0.4, 0.6 * norm_g[0] + 0.4 * norm_r[0]))
        assert results[1] == pytest.approx((0.8, 0.4, 0.6 * norm_g[1] + 0.4 * norm_r[1]))

    async def test_zero_range_end_to_end(self) -> None:
        config = make_config()
        grammar = FakeMetricScorer([0.5, 0.5])
        readability = FakeMetricScorer([0.5, 0.5])
        scorer = CompositeScorer(config, "en", grammar, readability)
        results = await scorer.score_batch(["a", "b"])
        assert results[0][2] == pytest.approx(0.5)
        assert results[1][2] == pytest.approx(0.5)


class TestBackendGuards:
    def test_spacy_backend_is_rejected_by_the_config(self) -> None:
        # F1-D22: бэкенд spacy удалён — значение отклоняется на уровне конфига.
        with pytest.raises(InvalidConfigError, match="scoring.backend"):
            make_config(scoring=ScoringConfig(backend="spacy"))

    def test_missing_transformers_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            importlib.util,
            "find_spec",
            lambda name, package=None: None,
        )
        config = make_config()
        with pytest.raises(InvalidConfigError, match=r"\[scoring\]"):
            CompositeScorer(config, "en")

    def test_real_scorers_are_built_when_transformers_exist(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from types import SimpleNamespace

        from itersum.scoring.grammar import GrammarScorer
        from itersum.scoring.readability import ReadabilityScorer

        monkeypatch.setattr(
            importlib.util, "find_spec", lambda name, package=None: SimpleNamespace()
        )
        en = CompositeScorer(make_config(), "en")
        assert isinstance(en._grammar, GrammarScorer)
        assert isinstance(en._readability, ReadabilityScorer)
        ru = CompositeScorer(make_config(), "ru")
        assert isinstance(ru._readability, _ProxyReadability)


class TestProxyAdapter:
    async def test_proxy_adapter_scores_ru(self) -> None:
        adapter = _ProxyReadability()
        assert await adapter.score("Кот. Пёс. Слон.") > 0.9
