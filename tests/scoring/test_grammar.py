"""D2 tests: GrammarScorer — lazy loading, exact positive labels, routing, cache."""

import sys
import threading
from types import ModuleType, SimpleNamespace

import pytest

from itersum.config import ClientConfig, SummarizerConfig
from itersum.exceptions import InvalidConfigError
from itersum.scoring.grammar import GrammarScorer

EN_POSITIVE = "grammatical"
RU_POSITIVE = "acceptable"


class FakePipeline:
    """Callable pipeline substitute recording threads and returning scripted outputs."""

    def __init__(
        self,
        outputs: list[list[dict[str, object]]],
        id2label: dict[int, str],
    ) -> None:
        self._outputs = outputs
        self.model = SimpleNamespace(config=SimpleNamespace(id2label=id2label))
        self.calls = 0
        self.threads: set[int] = set()

    def __call__(self, texts: list[str], **kwargs: object) -> list[list[dict[str, object]]]:
        # The call contract is part of the D2 spec: enforce it in the fake.
        assert kwargs.get("truncation") is True
        assert kwargs.get("top_k") == len(self.model.config.id2label)
        assert kwargs.get("batch_size") == 32
        assert kwargs.get("max_length") == 512
        self.calls += 1
        self.threads.add(threading.get_ident())
        return [self._outputs[i % len(self._outputs)] for i in range(len(texts))]


def install_fake_transformers(
    monkeypatch: pytest.MonkeyPatch,
    outputs: list[list[dict[str, object]]],
    id2label: dict[int, str],
    model_names: list[str],
) -> list[FakePipeline]:
    fake = ModuleType("transformers")
    installed: list[FakePipeline] = []

    def pipeline_factory(*args: object, model: str, **kwargs: object) -> FakePipeline:
        model_names.append(model)
        pipeline = FakePipeline(outputs, id2label)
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


def en_output(positive: float, negative: float) -> list[dict[str, object]]:
    # "ungrammatical" listed first on purpose: the substring trap.
    return [
        {"label": "ungrammatical", "score": negative},
        {"label": EN_POSITIVE, "score": positive},
    ]


def ru_output(positive: float, negative: float) -> list[dict[str, object]]:
    return [
        {"label": "unacceptable", "score": negative},
        {"label": RU_POSITIVE, "score": positive},
    ]


class TestLazyAndThreaded:
    async def test_lazy_loading_and_single_load(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(sys.modules, "transformers", None)  # import would fail
        config = make_config()
        scorer = GrammarScorer(config, "en")  # no import happens here
        assert scorer is not None

        model_names: list[str] = []
        install_fake_transformers(
            monkeypatch, [en_output(0.9, 0.1)], {0: EN_POSITIVE, 1: "ungrammatical"}, model_names
        )
        await scorer.score("Один. Два.")
        await scorer.score("Три.")
        assert model_names == ["agentlans/snowflake-arctic-xs-grammar-classifier"]

    async def test_pipeline_runs_in_another_thread(self, monkeypatch: pytest.MonkeyPatch) -> None:
        model_names: list[str] = []
        installed = install_fake_transformers(
            monkeypatch, [en_output(0.9, 0.1)], {0: EN_POSITIVE, 1: "ungrammatical"}, model_names
        )
        scorer = GrammarScorer(make_config(), "en")
        await scorer.score("Один.")
        assert installed[0].threads
        assert threading.get_ident() not in installed[0].threads


class TestPositiveLabels:
    async def test_exact_label_not_first_entry(self, monkeypatch: pytest.MonkeyPatch) -> None:
        model_names: list[str] = []
        install_fake_transformers(
            monkeypatch, [en_output(0.9, 0.1)], {0: EN_POSITIVE, 1: "ungrammatical"}, model_names
        )
        scorer = GrammarScorer(make_config(), "en")
        assert await scorer.score("Один.") == pytest.approx(0.9)

    async def test_ru_uses_acceptable_label(self, monkeypatch: pytest.MonkeyPatch) -> None:
        model_names: list[str] = []
        install_fake_transformers(
            monkeypatch, [ru_output(0.8, 0.2)], {0: "unacceptable", 1: RU_POSITIVE}, model_names
        )
        scorer = GrammarScorer(make_config(), "ru")
        assert await scorer.score("Один.") == pytest.approx(0.8)
        assert model_names == ["s-nlp/ruRoberta-large-RuCoLa-v1"]

    async def test_en_loads_en_model(self, monkeypatch: pytest.MonkeyPatch) -> None:
        model_names: list[str] = []
        install_fake_transformers(
            monkeypatch, [en_output(0.5, 0.5)], {0: EN_POSITIVE, 1: "ungrammatical"}, model_names
        )
        await GrammarScorer(make_config(), "en").score("One.")
        assert model_names == ["agentlans/snowflake-arctic-xs-grammar-classifier"]


class TestValidation:
    def test_unknown_model_raises(self) -> None:
        config = make_config(grammar_model_en="custom/model")
        with pytest.raises(InvalidConfigError, match="positive label"):
            GrammarScorer(config, "en")

    def test_unknown_language_raises(self) -> None:
        with pytest.raises(InvalidConfigError, match="language"):
            GrammarScorer(make_config(), "de")

    def test_config_rejects_agentlans_ru(self) -> None:
        with pytest.raises(InvalidConfigError, match="grammar_model_ru"):
            make_config(grammar_model_ru="agentlans/anything")


class TestScoringSemantics:
    async def test_mean_over_sentences(self, monkeypatch: pytest.MonkeyPatch) -> None:
        model_names: list[str] = []
        install_fake_transformers(
            monkeypatch,
            [en_output(0.9, 0.1), en_output(0.5, 0.5)],
            {0: EN_POSITIVE, 1: "ungrammatical"},
            model_names,
        )
        scorer = GrammarScorer(make_config(), "en")
        assert await scorer.score("Один. Два.") == pytest.approx(0.7)

    async def test_whitespace_only_falls_back_to_whole_text(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model_names: list[str] = []
        installed = install_fake_transformers(
            monkeypatch, [en_output(0.4, 0.6)], {0: EN_POSITIVE, 1: "ungrammatical"}, model_names
        )
        scorer = GrammarScorer(make_config(), "en")
        assert await scorer.score("   ") == pytest.approx(0.4)
        assert installed[0].calls == 1

    async def test_missing_positive_label_at_load_raises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model_names: list[str] = []
        install_fake_transformers(monkeypatch, [en_output(0.9, 0.1)], {0: "other"}, model_names)
        scorer = GrammarScorer(make_config(), "en")
        with pytest.raises(InvalidConfigError, match="positive label"):
            await scorer.score("Один.")

    async def test_missing_label_entry_yields_zero(self, monkeypatch: pytest.MonkeyPatch) -> None:
        model_names: list[str] = []
        install_fake_transformers(
            monkeypatch,
            [[{"label": "zzz", "score": 0.5}]],
            {0: EN_POSITIVE, 1: "ungrammatical"},
            model_names,
        )
        scorer = GrammarScorer(make_config(), "en")
        assert await scorer.score("Один.") == 0.0

    async def test_cache_by_text(self, monkeypatch: pytest.MonkeyPatch) -> None:
        model_names: list[str] = []
        installed = install_fake_transformers(
            monkeypatch, [en_output(0.9, 0.1)], {0: EN_POSITIVE, 1: "ungrammatical"}, model_names
        )
        scorer = GrammarScorer(make_config(), "en")
        await scorer.score("Один.")
        await scorer.score("Один.")
        assert installed[0].calls == 1
        await scorer.score("Два.")
        assert installed[0].calls == 2


@pytest.mark.model
class TestAppendixA:
    async def test_ru_pair_scores_grammatical_higher(self) -> None:
        scorer = GrammarScorer(make_config(), "ru")
        ok = await scorer.score("Мама мыла раму.")
        bad = await scorer.score("Мама мыть рама.")
        assert ok > bad

    async def test_en_pair_scores_grammatical_higher(self) -> None:
        scorer = GrammarScorer(make_config(), "en")
        ok = await scorer.score("The cat sat on the mat.")
        bad = await scorer.score("Cat the on sat mat the.")
        assert ok > bad
