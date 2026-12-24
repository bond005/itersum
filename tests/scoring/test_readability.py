"""D3 tests: EN readability scorer and the RU proxy heuristic."""

import sys
import threading
from types import ModuleType, SimpleNamespace

import pytest

from itersum.config import ClientConfig, SummarizerConfig
from itersum.scoring.proxy_ru import (
    lexical_diversity,
    long_word_share,
    mean_words_per_sentence,
    proxy_readability,
)
from itersum.scoring.readability import ReadabilityScorer


class FakePipeline:
    def __init__(self, years: list[float]) -> None:
        self._years = years
        self.model = SimpleNamespace(config=SimpleNamespace(id2label={0: "LABEL_0"}))
        self.calls = 0
        self.threads: set[int] = set()

    def __call__(self, texts: list[str], **kwargs: object) -> list[list[dict[str, object]]]:
        assert kwargs.get("truncation") is True
        self.calls += 1
        self.threads.add(threading.get_ident())
        return [
            [{"label": "LABEL_0", "score": self._years[i % len(self._years)]}]
            for i in range(len(texts))
        ]


def install_fake_transformers(
    monkeypatch: pytest.MonkeyPatch, years: list[float], model_names: list[str]
) -> list[FakePipeline]:
    fake = ModuleType("transformers")
    installed: list[FakePipeline] = []

    def pipeline_factory(*args: object, model: str, **kwargs: object) -> FakePipeline:
        model_names.append(model)
        pipeline = FakePipeline(years)
        installed.append(pipeline)
        return pipeline

    fake.pipeline = pipeline_factory  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake)
    return installed


def make_config(**overrides: object) -> SummarizerConfig:
    values: dict[str, object] = {
        "max_input_tokens": 4096,
        "client": ClientConfig(model="gpt-4o-mini"),
    }
    values.update(overrides)
    return SummarizerConfig(**values)  # type: ignore[arg-type]


class TestEnNormalization:
    @pytest.mark.parametrize(
        ("years", "expected"),
        [(1.0, 1.0), (20.0, 0.0), (10.5, 0.5), (0.5, 1.0), (25.0, 0.0)],
    )
    async def test_scale_inversion_and_clipping(
        self, monkeypatch: pytest.MonkeyPatch, years: float, expected: float
    ) -> None:
        model_names: list[str] = []
        install_fake_transformers(monkeypatch, [years], model_names)
        scorer = ReadabilityScorer(make_config())
        assert await scorer.score("Текст.") == pytest.approx(expected)

    async def test_lazy_single_load_and_cache(self, monkeypatch: pytest.MonkeyPatch) -> None:
        model_names: list[str] = []
        installed = install_fake_transformers(monkeypatch, [5.0], model_names)
        scorer = ReadabilityScorer(make_config())
        await scorer.score("Один.")
        await scorer.score("Один.")
        await scorer.score("Два.")
        assert model_names == ["agentlans/deberta-v3-base-readability-v2"]
        assert installed[0].calls == 2  # cached for the same text

    async def test_thread_pool(self, monkeypatch: pytest.MonkeyPatch) -> None:
        model_names: list[str] = []
        installed = install_fake_transformers(monkeypatch, [5.0], model_names)
        await ReadabilityScorer(make_config()).score("Один.")
        assert threading.get_ident() not in installed[0].threads


class TestRuComponents:
    def test_short_sentences(self) -> None:
        text = "Кот. Пёс. Слон."
        assert mean_words_per_sentence(text) == pytest.approx(1.0)
        assert long_word_share(text) == 0.0
        assert lexical_diversity(text) == pytest.approx(1.0)

    def test_long_words_and_low_diversity(self) -> None:
        text = "абракадабра абракадабра абракадабра абракадабра"
        assert long_word_share(text) == pytest.approx(1.0)
        assert lexical_diversity(text) == pytest.approx(1 / 4)
        assert mean_words_per_sentence(text) == pytest.approx(4.0)

    def test_empty_input(self) -> None:
        assert mean_words_per_sentence("") == 0.0
        assert long_word_share("   ") == 0.0
        assert lexical_diversity("") == 0.0


class TestRuProxy:
    def test_endpoints(self) -> None:
        assert proxy_readability("Кот. Пёс. Слон.") > 0.9
        long_text = (
            "Абракадабра абракадабра абракадабра абракадабра абракадабра абракадабра "
            "абракадабра абракадабра абракадабра."
        )
        assert proxy_readability(long_text) < 0.5

    def test_scores_in_unit_interval(self) -> None:
        for text in ("Кот. Пёс. Слон.", "Абракадабра абракадабра абракадабра.", "слово " * 40):
            score = proxy_readability(text)
            assert 0.0 <= score <= 1.0

    def test_empty_input_scores_zero(self) -> None:
        assert proxy_readability("") == 0.0
        assert proxy_readability("   \n") == 0.0

    def test_no_model_calls(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(sys.modules, "transformers", None)
        assert proxy_readability("Кот. Пёс. Слон.") > 0.9


@pytest.mark.model
class TestEnModel:
    async def test_simple_beats_convoluted(self) -> None:
        scorer = ReadabilityScorer(make_config())
        simple = await scorer.score("The cat sat on the mat.")
        convoluted = await scorer.score(
            "Notwithstanding the aforementioned considerations, the feline quadruped "
            "subsequently assumed a seated posture upon the woven floor covering."
        )
        assert simple > convoluted
