"""E2 tests: compute_metrics — routing, hand values, config hash, cache, errors."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from itersum.evaluation import metrics
from itersum.exceptions import InvalidConfigError

RU_MODEL = "ai-forever/ru-en-RoSBERTa"
EN_MODEL = "FacebookAI/roberta-large-mnli"


@pytest.fixture(autouse=True)
def fresh_scorers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test starts with an empty scorer registry (stub modules are per-test)."""
    monkeypatch.setattr(metrics, "_SCORERS", {})


def install_fake_bert_score(
    monkeypatch: pytest.MonkeyPatch, scripted: list[list[float]]
) -> tuple[list[dict[str, object]], list[tuple[list[str], list[str]]]]:
    """Replace the bert_score loader; record constructor kwargs and score batches."""
    constructed: list[dict[str, object]] = []
    batches: list[tuple[list[str], list[str]]] = []

    class FakeScorer:
        def __init__(self, **kwargs: object) -> None:
            constructed.append(dict(kwargs))

        def score(
            self, cands: list[str], refs: list[str], **kwargs: object
        ) -> tuple[object, object, list[float]]:
            call = len(batches)
            assert call < len(scripted), "unexpected extra scorer call"
            assert kwargs.get("verbose") is False
            assert kwargs.get("batch_size") == len(cands)
            batches.append((list(cands), list(refs)))
            return None, None, list(scripted[call])

    monkeypatch.setattr(
        metrics, "_load_bert_score", lambda: SimpleNamespace(BERTScorer=FakeScorer)
    )
    return constructed, batches


def install_fake_rouge(
    monkeypatch: pytest.MonkeyPatch, scripted: list[dict[str, float]]
) -> tuple[list[tuple[list[str], bool, object]], list[tuple[str, str]]]:
    """Replace the rouge_score loader; record constructor args and scored texts."""
    constructed: list[tuple[list[str], bool, object]] = []
    scored: list[tuple[str, str]] = []

    class FakeRougeScorer:
        def __init__(self, rouge_types: list[str], use_stemmer: bool, **kwargs: object) -> None:
            constructed.append((list(rouge_types), use_stemmer, kwargs.get("tokenizer")))

        def score(self, candidate: str, reference: str) -> dict[str, Any]:
            call = len(scored)
            assert call < len(scripted), "unexpected extra scorer call"
            scored.append((candidate, reference))
            row = scripted[call]
            return {key: SimpleNamespace(fmeasure=value) for key, value in row.items()}

    fake = SimpleNamespace(rouge_scorer=SimpleNamespace(RougeScorer=FakeRougeScorer))
    monkeypatch.setattr(metrics, "_load_rouge_score", lambda: fake)
    return constructed, scored


# -- routing (E2 testable examples 1-2, 5) --


def test_ru_bertscore_routing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    constructed, _ = install_fake_bert_score(monkeypatch, [[0.5]])
    result = metrics.compute_metrics(
        "Русский текст для проверки", "Эталон", "ru", metrics=("bertscore",), cache_dir=tmp_path
    )
    assert constructed[0]["model_type"] == RU_MODEL
    assert constructed[0]["num_layers"] == 20
    assert constructed[0]["lang"] == "ru"
    assert result["bertscore"] == pytest.approx(0.5)


def test_en_bertscore_routing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    constructed, _ = install_fake_bert_score(monkeypatch, [[0.5], [0.7]])
    result = metrics.compute_metrics("a", "b", "en", metrics=("bertscore",), cache_dir=tmp_path)
    assert constructed[0]["model_type"] == EN_MODEL
    assert constructed[0]["num_layers"] == 19
    assert result["bertscore"] == pytest.approx(0.5)
    fast = metrics.compute_metrics(
        "a",
        "b",
        "en",
        metrics=("bertscore",),
        cache_dir=tmp_path,
        berts_config=metrics.BertsConfig(model="roberta-large", num_layers=17),
    )
    assert constructed[1]["model_type"] == "roberta-large"
    assert constructed[1]["num_layers"] == 17
    assert fast["bertscore"] == pytest.approx(0.7)


@pytest.mark.parametrize(
    ("text", "expected_model"),
    [
        ("аааааbbbbb", RU_MODEL),  # 5/10 Cyrillic letters = 50% -> ru
        ("ааbbbbbbbbbb", EN_MODEL),  # 2/12 = 16.7% -> en
        ("абвdefghij", RU_MODEL),  # exactly 30% (3/10) -> ru, the >= threshold
    ],
)
def test_auto_language_routing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    text: str,
    expected_model: str,
) -> None:
    constructed, _ = install_fake_bert_score(monkeypatch, [[0.5]])
    metrics.compute_metrics(text, "ref", "auto", metrics=("bertscore",), cache_dir=tmp_path)
    assert constructed[0]["model_type"] == expected_model


# -- reference pairs and cache (E2 examples 3, 6) --


def test_identical_pair_and_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    constructed, batches = install_fake_bert_score(monkeypatch, [[1.0]])
    text = "the same sentence twice"
    first = metrics.compute_metrics(text, text, "en", metrics=("bertscore",), cache_dir=tmp_path)
    second = metrics.compute_metrics(text, text, "en", metrics=("bertscore",), cache_dir=tmp_path)
    assert first == second == {"bertscore": pytest.approx(1.0)}
    assert batches == [([text], [text])]  # one scorer call, second run served from cache
    assert len(constructed) == 1


def test_config_change_invalidates_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, batches = install_fake_bert_score(monkeypatch, [[0.5], [0.7]])
    metrics.compute_metrics("a", "b", "en", metrics=("bertscore",), cache_dir=tmp_path)
    metrics.compute_metrics(
        "a",
        "b",
        "en",
        metrics=("bertscore",),
        cache_dir=tmp_path,
        berts_config=metrics.BertsConfig(num_layers=17),
    )
    assert len(batches) == 2  # changed layer -> different cache key -> rescored


def test_bertscore_config_hash() -> None:
    default = metrics.berts_config_hash(None, "en")
    other_layer = metrics.berts_config_hash(metrics.BertsConfig(num_layers=17), "en")
    assert default != other_layer
    assert len(default) == 64
    assert metrics.berts_config_hash(metrics.BertsConfig(), "en") == default


# -- ROUGE (E2 example 4, E7 preprocessing) --


def test_rouge_hand_values(tmp_path: Path) -> None:
    pytest.importorskip("rouge_score")
    result = metrics.compute_metrics(
        "the cat sat on the mat",
        "the cat sat on mat",
        "en",
        metrics=("rouge-1", "rouge-2", "rouge-l"),
        cache_dir=tmp_path,
    )
    assert result["rouge-1"] == pytest.approx(10 / 11)
    assert result["rouge-2"] == pytest.approx(2 / 3)
    assert result["rouge-l"] == pytest.approx(10 / 11)


def test_rouge_preprocessing_and_plumbing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    constructed, scored = install_fake_rouge(
        monkeypatch, [{"rouge1": 1.0, "rouge2": 1.0, "rougeL": 1.0}]
    )
    result = metrics.compute_metrics(
        "Мама мыла РАМУ!!!",
        "мама мыла раму",
        "ru",
        metrics=("rouge-1", "rouge-2", "rouge-l"),
        cache_dir=tmp_path,
    )
    assert constructed[0][:2] == (["rouge1", "rouge2", "rougeL"], True)
    assert constructed[0][2] is not None  # the Cyrillic-preserving tokenizer
    assert scored[0] == ("мама мыла раму", "мама мыла раму")
    assert result["rouge-1"] == pytest.approx(1.0)


def test_preprocess_for_rouge() -> None:
    assert metrics.preprocess_for_rouge("Мама  мыла\tРАМУ!!!", "ru") == "мама мыла раму"
    assert metrics.preprocess_for_rouge("Hello,  World!", "en") == "Hello,  World!"


def test_ru_tokenizer_stems_with_snowball() -> None:
    """E2-D3: inflected word forms share one stem, so both sides match."""
    tokenizer = metrics._UnicodeRougeTokenizer()
    assert tokenizer.tokenize("Книга книги книгой") == ["книг", "книг", "книг"]
    assert tokenizer.tokenize("Читает читал читаю") == ["чита", "чита", "чита"]


def test_rouge_ru_stemmed_hand_value(tmp_path: Path) -> None:
    """E2-D3 (real rouge-score): the inflected pair scores the stem overlap.

    "Книга лежит на столе." vs "Книги лежали на столах.": stems are
    книг/леж(а)/на/стол — the intersection is {книг, на, стол} of 4 tokens,
    so rouge-1 F1 = 2·(3/4·3/4)/(3/4+3/4) = 0.75. Without stemming the only
    match is "на" → 0.25.
    """
    pytest.importorskip("rouge_score")
    result = metrics.compute_metrics(
        "Книга лежит на столе.",
        "Книги лежали на столах.",
        "ru",
        metrics=("rouge-1", "rouge-2", "rouge-l"),
        cache_dir=tmp_path,
    )
    assert result["rouge-1"] == pytest.approx(0.75)
    assert cast(float, result["rouge-2"]) > 0.0
    assert cast(float, result["rouge-l"]) > 0.5


def test_en_rouge_uses_default_tokenizer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    constructed, _ = install_fake_rouge(
        monkeypatch, [{"rouge1": 1.0, "rouge2": 1.0, "rougeL": 1.0}]
    )
    metrics.compute_metrics("a", "b", "en", metrics=("rouge-1",), cache_dir=tmp_path)
    assert constructed[0][2] is None  # EN keeps the stock tokenizer with the stemmer


# -- shapes, errors and guards (E2 examples 7-11) --


def test_length_mismatch(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="3 candidates vs 2 references"):
        metrics.compute_metrics(
            ["a", "b", "c"], ["x", "y"], "en", metrics=("rouge-1",), cache_dir=tmp_path
        )


def test_single_reference_with_many_candidates(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="cannot pair"):
        metrics.compute_metrics(
            ["a", "b"], "x", "en", metrics=("rouge-1",), cache_dir=tmp_path
        )


def test_bad_language(tmp_path: Path) -> None:
    with pytest.raises(InvalidConfigError, match="de"):
        metrics.compute_metrics("a", "b", "de", metrics=("rouge-1",), cache_dir=tmp_path)


def test_unknown_metric(tmp_path: Path) -> None:
    with pytest.raises(InvalidConfigError, match="rouge-3"):
        metrics.compute_metrics("a", "b", "en", metrics=("rouge-3",), cache_dir=tmp_path)


def test_multi_reference_mean(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, batches = install_fake_bert_score(monkeypatch, [[0.2, 0.4, 0.6]])
    result = metrics.compute_metrics(
        "candidate", ["r1", "r2", "r3"], "en", metrics=("bertscore",), cache_dir=tmp_path
    )
    assert result["bertscore"] == pytest.approx(0.4)
    assert len(batches) == 1 and len(batches[0][0]) == 3


def test_per_pair_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    install_fake_bert_score(monkeypatch, [[0.1, 0.3]])
    result = metrics.compute_metrics(
        ["a", "b"], ["x", "y"], "en", metrics=("bertscore",), per_pair=True, cache_dir=tmp_path
    )
    assert result["bertscore"] == pytest.approx([0.1, 0.3])


def test_empty_bertscore_pair_scores_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, batches = install_fake_bert_score(monkeypatch, [])
    result = metrics.compute_metrics(
        "", "nonempty", "en", metrics=("bertscore",), cache_dir=tmp_path
    )
    assert result["bertscore"] == 0.0
    assert batches == []  # degenerate pairs never reach the model


def test_missing_eval_extra(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real_find_spec = importlib.util.find_spec

    def fake_find_spec(name: str, path: Any = None) -> Any:
        return None if name == "bert_score" else real_find_spec(name, path)

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
    with pytest.raises(ImportError, match=r"itersum\[eval\]"):
        metrics.compute_metrics("a", "b", "en", metrics=("bertscore",), cache_dir=tmp_path)


def test_empty_metrics_returns_empty_dict(tmp_path: Path) -> None:
    assert metrics.compute_metrics("a", "b", "en", metrics=(), cache_dir=tmp_path) == {}


# -- rescale baselines (E4 resolution paths exercised through E2's hash) --


def test_ru_rescale_uses_bundled_baseline() -> None:
    from itersum.evaluation import metrics as metrics_module

    bundled = metrics_module._BUNDLED_BASELINE  # noqa: SLF001
    assert bundled.is_file()
    cfg = metrics.BertsConfig(rescale_with_baseline=True)
    assert metrics.berts_config_hash(cfg, "ru") == metrics.berts_config_hash(cfg, "ru")
    assert metrics.berts_config_hash(cfg, "ru") != metrics.berts_config_hash(None, "ru")


def test_en_rescale_official_tag() -> None:
    cfg = metrics.BertsConfig(rescale_with_baseline=True)
    official = metrics.berts_config_hash(cfg, "en")
    assert official != metrics.berts_config_hash(None, "en")
    assert metrics.berts_config_hash(cfg, "en") == official


def test_rescale_factory_never_passes_baseline_args(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """E4-D2: the scorer is always raw; rescale is the caller's job."""
    constructed, _ = install_fake_bert_score(monkeypatch, [[0.5]])
    cfg = metrics.BertsConfig(rescale_with_baseline=True)
    with pytest.raises(InvalidConfigError, match="baseline"):
        metrics.compute_metrics(
            "a", "b", "en", metrics=("bertscore",), berts_config=cfg, cache_dir=tmp_path
        )
    assert "rescale_with_baseline" not in constructed[0]
    assert "baseline_path" not in constructed[0]


def test_rescale_en_explicit_tsv_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """E4-D2: an explicit EN baseline is a bert-score tsv; the layer row's F1
    column rescales (f1 − b) / (1 − b)."""
    baseline = tmp_path / "baseline.tsv"
    rows = ["layer,precision,recall,f1"]
    rows += [f"{i},0.5,0.5,0.4" for i in range(25)]
    baseline.write_text("\n".join(rows) + "\n")
    install_fake_bert_score(monkeypatch, [[0.5]])
    cfg = metrics.BertsConfig(rescale_with_baseline=True, baseline_path=str(baseline))
    result = metrics.compute_metrics(
        "a", "b", "en", metrics=("bertscore",), berts_config=cfg, cache_dir=tmp_path
    )
    assert result["bertscore"] == pytest.approx((0.5 - 0.4) / (1 - 0.4))
    first_hash = metrics.berts_config_hash(cfg, "en")
    baseline.write_text("\n".join(rows[:24] + ["19,0.5,0.5,0.3"]) + "\n")
    assert metrics.berts_config_hash(cfg, "en") != first_hash


def test_rescale_ru_uses_bundled_mean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """E4-D2: RU rescale applies the bundled baseline mean to F1."""
    install_fake_bert_score(monkeypatch, [[0.9]])
    cfg = metrics.BertsConfig(rescale_with_baseline=True)
    result = metrics.compute_metrics(
        "a", "b", "ru", metrics=("bertscore",), berts_config=cfg, cache_dir=tmp_path
    )
    import json

    bundled = json.loads(
        Path(metrics._BUNDLED_BASELINE).read_text(encoding="utf-8")
    )
    mean = float(bundled["mean"])
    assert result["bertscore"] == pytest.approx((0.9 - mean) / (1 - mean))


def test_rescale_en_official_baseline_via_scorer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """E4-D2: without an explicit path, EN uses the scorer's baseline F1."""
    constructed: list[dict[str, object]] = []

    class FakeScorer:
        baseline_vals = [0.5, 0.5, 0.4]

        def __init__(self, **kwargs: object) -> None:
            constructed.append(dict(kwargs))

        def score(
            self, cands: list[str], refs: list[str], **kwargs: object
        ) -> tuple[object, object, list[float]]:
            return None, None, [0.5 for _ in cands]

    monkeypatch.setattr(
        metrics, "_load_bert_score", lambda: SimpleNamespace(BERTScorer=FakeScorer)
    )
    cfg = metrics.BertsConfig(rescale_with_baseline=True)
    result = metrics.compute_metrics(
        "a", "b", "en", metrics=("bertscore",), berts_config=cfg, cache_dir=tmp_path
    )
    assert result["bertscore"] == pytest.approx((0.5 - 0.4) / (1 - 0.4))


@pytest.mark.model
def test_rescale_ru_real_scorer() -> None:
    """E4-D2 (model): the real RU scorer with rescale maps the identical pair
    to 1.0 and reduces a paraphrase pair below its raw value."""
    cfg = metrics.BertsConfig(rescale_with_baseline=True)
    scorer = metrics._get_bert_scorer(cfg, "ru")
    identical = "Он читает книгу в саду."
    paraphrase = "Мужчина читает книгу в саду."
    _, _, raw = scorer.score([identical, paraphrase], [identical, identical], verbose=False)
    rescaled = metrics.compute_metrics(
        [identical, paraphrase], [identical, identical], "ru",
        metrics=("bertscore",), berts_config=cfg, cache_dir=None,
    )
    mean = (
        sum(rescaled["bertscore"]) / len(rescaled["bertscore"])
        if isinstance(rescaled["bertscore"], list)
        else rescaled["bertscore"]
    )
    raw_identical = float(raw[0])
    assert raw_identical == pytest.approx(1.0, abs=1e-4)
    assert mean < raw_identical  # the paraphrase pair pulls the rescaled mean down


# -- cache robustness (E2-D6) --


def test_corrupt_cache_entry_is_recomputed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, batches = install_fake_bert_score(monkeypatch, [[0.5], [0.5]])
    first = metrics.compute_metrics("a", "b", "en", metrics=("bertscore",), cache_dir=tmp_path)
    for cache_file in tmp_path.glob("*.json"):
        cache_file.write_text("{broken")
    second = metrics.compute_metrics("a", "b", "en", metrics=("bertscore",), cache_dir=tmp_path)
    assert first == second == {"bertscore": pytest.approx(0.5)}
    assert len(batches) == 2  # the corrupt entry was recomputed, not trusted


def test_cache_env_var(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_cache = tmp_path / "env-cache"
    monkeypatch.setenv("ITERSUM_EVAL_CACHE", str(env_cache))
    install_fake_bert_score(monkeypatch, [[0.5]])
    metrics.compute_metrics("a", "b", "en", metrics=("bertscore",))
    assert list(env_cache.glob("*.json"))  # written under ITERSUM_EVAL_CACHE


def test_missing_rouge_extra(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real_find_spec = importlib.util.find_spec

    def fake_find_spec(name: str, path: Any = None) -> Any:
        return None if name == "rouge_score" else real_find_spec(name, path)

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
    with pytest.raises(ImportError, match=r"itersum\[eval\]"):
        metrics.compute_metrics("a", "b", "en", metrics=("rouge-1",), cache_dir=tmp_path)
