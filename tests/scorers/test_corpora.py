"""F1 tests: corpus assembly with provenance (F1 examples 1-4 additions)."""

from __future__ import annotations

import pytest
from train.corpora import (
    SOURCE_LLM_SUMMARIES,
    SOURCE_SYNTHETIC,
    SOURCE_WIKIPEDIA,
    CorpusConfig,
    CorpusSource,
    SentenceRecord,
    build_corpus,
    filter_sentences,
    positive_share_check,
    provenance_summary,
    records_from_texts,
    sample_for_share_check,
    split_into_sentences,
)
from train.label import check_license_marker, score_teacher

from itersum.exceptions import InvalidConfigError

# -- sentence splitting and filtering -----------------------------------------


def test_split_into_sentences() -> None:
    assert split_into_sentences("Первое предложение. Второе! Третье?") == [
        "Первое предложение.",
        "Второе!",
        "Третье?",
    ]
    assert split_into_sentences("") == []


def test_filter_sentences_rules() -> None:
    ru = [
        "Короткое.",  # < 15 символов
        "Очень длинное " * 60,  # > 400 символов
        "Да нет.",  # < 3 слов
        "English words are fine here.",  # нет кириллицы
        "Это нормальное русское предложение для корпуса.",  # подходит
    ]
    assert filter_sentences(ru, "ru") == ["Это нормальное русское предложение для корпуса."]
    en = ["This is a proper English sentence.", "Это русский текст."]
    assert filter_sentences(en, "en") == ["This is a proper English sentence."]
    with pytest.raises(InvalidConfigError, match="language"):
        filter_sentences(["x"], "de")


def test_records_carry_provenance() -> None:
    records = records_from_texts(
        ["Привет мир, как дела?"], SOURCE_WIKIPEDIA, {"revision": "v1"}
    )
    assert records == [
        SentenceRecord("Привет мир, как дела?", SOURCE_WIKIPEDIA, {"revision": "v1"})
    ]
    with pytest.raises(InvalidConfigError, match="unknown source"):
        records_from_texts(["x"], "unknown", {})


# -- corpus assembly -----------------------------------------------------------

WIKI_TEXTS = [
    f"Википедийное предложение номер {i} для корпуса дистилляции."
    for i in range(150_000)
]
SUMMARY_TEXTS = [f"Краткий саммари-ответ номер {i} от слабой модели." for i in range(60_000)]
SYNTHETIC_TEXTS = [f"Искажённый синтетический хвост номер {i}." for i in range(10_000)]


def make_config(**overrides: object) -> CorpusConfig:
    kwargs: dict[str, object] = {
        "model": "grammar_ru",
        "language": "ru",
        "min_sentences": 200_000,
        "seed": 42,
        "sources": {
            SOURCE_WIKIPEDIA: CorpusSource(
                SOURCE_WIKIPEDIA, WIKI_TEXTS, {"revision": "2024-01-01"}
            ),
            SOURCE_LLM_SUMMARIES: CorpusSource(
                SOURCE_LLM_SUMMARIES, SUMMARY_TEXTS, {"model": "meno-lite-0.2"}
            ),
            SOURCE_SYNTHETIC: CorpusSource(SOURCE_SYNTHETIC, SYNTHETIC_TEXTS, {"kind": "tails"}),
        },
    }
    kwargs.update(overrides)
    return CorpusConfig(**kwargs)  # type: ignore[arg-type]


def test_build_corpus_volume_and_sources() -> None:
    records = build_corpus("grammar_ru", make_config())
    assert len(records) == 220_000
    counts = provenance_summary(records)["counts"]
    assert counts == {
        SOURCE_WIKIPEDIA: 150_000,
        SOURCE_LLM_SUMMARIES: 60_000,
        SOURCE_SYNTHETIC: 10_000,
    }
    assert provenance_summary(records)["provenance"][SOURCE_WIKIPEDIA] == {"revision": "2024-01-01"}


def test_build_corpus_below_minimum_raises() -> None:
    small = make_config(min_sentences=300_000)
    with pytest.raises(InvalidConfigError, match="min_sentences"):
        build_corpus("grammar_ru", small)


def test_build_corpus_model_mismatch_raises() -> None:
    with pytest.raises(InvalidConfigError, match="config.model"):
        build_corpus("grammar_en", make_config())


def test_sample_for_share_check() -> None:
    records = build_corpus("grammar_ru", make_config())
    sample = sample_for_share_check(records, size=5_000, seed=7)
    assert len(sample) == 5_000
    assert sample == sample_for_share_check(records, size=5_000, seed=7)  # deterministic
    assert sample_for_share_check(records[:100], size=5_000, seed=7) == records[:100]
    with pytest.raises(InvalidConfigError, match="size"):
        sample_for_share_check(records, size=0, seed=7)


def test_positive_share_check_window() -> None:
    assert positive_share_check("grammar_ru", [0.6] * 100) == pytest.approx(0.6)
    assert positive_share_check("grammar_ru", [0.2] * 50 + [0.8] * 50) == pytest.approx(0.5)
    with pytest.raises(InvalidConfigError, match="outside"):
        positive_share_check("grammar_ru", [0.95] * 100)
    with pytest.raises(InvalidConfigError, match="outside"):
        positive_share_check("grammar_ru", [0.05] * 100)
    with pytest.raises(InvalidConfigError, match="no teacher scores"):
        positive_share_check("grammar_ru", [])


# -- teacher scoring -----------------------------------------------------------


def test_score_teacher_unknown_model() -> None:
    with pytest.raises(InvalidConfigError, match="unknown model"):
        score_teacher("grammar_de", ["x"])


def test_score_teacher_license_gate(tmp_path) -> None:  # type: ignore[no-untyped-def]
    marker = tmp_path / "f1.md"
    marker.write_text("no evidence here")
    with pytest.raises(InvalidConfigError, match="license marker"):
        score_teacher("grammar_ru", ["Предложение."], license_marker=str(marker))
    with pytest.raises(InvalidConfigError, match="not found"):
        score_teacher("grammar_ru", ["Предложение."], license_marker=str(tmp_path / "absent.md"))
    marker.write_text("RuCoLA repository is Apache-2.0; third-party text caveat recorded.")
    check_license_marker(str(marker))  # passes


def test_score_teacher_readability_ru_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    import train.label as label_module

    monkeypatch.setattr(
        label_module, "proxy_readability", lambda text: 0.75 if text == "a" else 0.25
    )
    scores = score_teacher("readability_ru", ["a", "b"])
    assert scores == [0.75, 0.25]
    with pytest.raises(InvalidConfigError, match="outside \\[0, 1\\]"):
        score_teacher("readability_ru", ["a"], readability_ru_mapping=lambda s: 2 * s)


def test_score_teacher_grammar_positive_class(monkeypatch: pytest.MonkeyPatch) -> None:
    import train.label as label_module

    class FakeModel:
        config = type("Config", (), {"id2label": {0: "grammatical", 1: "ungrammatical"}})()

    class FakePipeline:
        def __init__(self, model: object, device: int) -> None:
            self.model = model
            self.kwargs: dict[str, object] = {}

        def __call__(self, sentences: list[str], **kwargs: object) -> list[list[dict[str, object]]]:
            self.kwargs = kwargs
            return [
                [{"label": "grammatical", "score": 0.8}, {"label": "ungrammatical", "score": 0.2}],
                [{"label": "grammatical", "score": 0.3}, {"label": "ungrammatical", "score": 0.7}],
            ]

    monkeypatch.setattr(
        label_module,
        "_load_classifier",
        lambda model_id, device: FakePipeline(FakeModel(), device),
    )
    scores = score_teacher("grammar_en", ["good", "bad"])
    assert scores == [0.8, 0.3]


def test_score_teacher_readability_en(monkeypatch: pytest.MonkeyPatch) -> None:
    import train.label as label_module

    class FakePipeline:
        def __init__(self, model_id: str, device: int) -> None:
            pass

        def __call__(self, sentences: list[str], **kwargs: object) -> list[list[dict[str, object]]]:
            return [[{"label": "LABEL_0", "score": 5.0}], [{"label": "LABEL_1", "score": 20.0}]]

    monkeypatch.setattr(
        label_module,
        "_load_classifier",
        lambda model_id, device: FakePipeline(model_id, device),
    )
    assert score_teacher("readability_en", ["easy", "hard"]) == [(20 - 5) / 19, 0.0]
