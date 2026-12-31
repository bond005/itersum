"""H9-D2 metrics integration tests: BertsConfig GTE fields, legacy hash
stability, GTE routing, cache invalidation and the no-silent-truncation error."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from tests.evaluation.test_gte import make_encoder

from itersum.evaluation import metrics
from itersum.evaluation.gte import GTE_LIMIT, GTE_MODEL, GTE_REVISION
from itersum.evaluation.metrics import BertsConfig, berts_config_hash, resolve_berts_config
from itersum.exceptions import InvalidConfigError


@dataclass
class GteEnv:
    encoder: Any
    loads: list[int]


# -- legacy hash stability (E2-D4: preserve existing results) --------------


def test_legacy_config_hashes_unchanged() -> None:
    """Values recorded on 2026-12-31 before the H9 extension: the cache keys
    of existing E2/E3 runs must not be invalidated by new fields."""
    assert berts_config_hash(None, "ru") == (
        "19a82b1979dc518d968c3b61bfbd8b4ca3a3b2db2bb66ae8201279720ad23cb7"
    )
    assert berts_config_hash(None, "en") == (
        "e30ee39dd4f21dc18be50122b0cea93810d90abd0851d6e7be9e9aa39625c3e9"
    )


def test_legacy_resolution_unchanged() -> None:
    assert resolve_berts_config(None, "ru") == BertsConfig(
        model="ai-forever/ru-en-RoSBERTa", num_layers=20
    )
    assert resolve_berts_config(None, "en") == BertsConfig(
        model="FacebookAI/roberta-large-mnli", num_layers=19
    )


# -- GTE configuration resolution -------------------------------------------


def test_gte_resolution_defaults_and_explicit_layer_zero() -> None:
    resolved = resolve_berts_config(BertsConfig(encoder="gte", num_layers=0), "ru")
    assert resolved.model == GTE_MODEL
    assert resolved.num_layers == 0  # 0 is a valid layer: embedding output
    assert resolved.revision == GTE_REVISION
    assert resolved.max_tokens == GTE_LIMIT
    assert resolved.precision == "fp32"
    assert resolved.overlap == 50


def test_gte_resolution_explicit_fields() -> None:
    resolved = resolve_berts_config(
        BertsConfig(
            encoder="gte",
            num_layers=7,
            revision="abc123",
            max_tokens=512,
            overlap=64,
            precision="fp32",
        ),
        "en",
    )
    assert resolved.num_layers == 7
    assert resolved.revision == "abc123"
    assert resolved.max_tokens == 512
    assert resolved.overlap == 64


def test_gte_requires_explicit_layer() -> None:
    with pytest.raises(InvalidConfigError, match="num_layers"):
        resolve_berts_config(BertsConfig(encoder="gte"), "ru")


def test_gte_rejects_other_models() -> None:
    with pytest.raises(InvalidConfigError, match="model"):
        resolve_berts_config(
            BertsConfig(encoder="gte", model="bert-base-uncased", num_layers=1), "en"
        )


def test_gte_layer_range_checked() -> None:
    with pytest.raises(InvalidConfigError, match="num_layers"):
        resolve_berts_config(BertsConfig(encoder="gte", num_layers=13), "en")


def test_legacy_rejects_gte_only_fields() -> None:
    with pytest.raises(InvalidConfigError, match="encoder"):
        resolve_berts_config(BertsConfig(num_layers=19, max_tokens=8192), "en")


# -- cache identity ----------------------------------------------------------


def test_gte_hash_includes_language() -> None:
    config = BertsConfig(encoder="gte", num_layers=3)
    assert berts_config_hash(config, "ru") != berts_config_hash(config, "en")


def test_gte_hash_changes_per_field(tmp_path: Path) -> None:
    base = BertsConfig(encoder="gte", num_layers=3)
    ru = berts_config_hash(base, "ru")
    baseline_file = tmp_path / "baseline.json"
    baseline_file.write_text('{"mean": 0.4}', encoding="utf-8")
    variants = [
        BertsConfig(encoder="gte", num_layers=4),
        BertsConfig(encoder="gte", num_layers=3, revision="other"),
        BertsConfig(encoder="gte", num_layers=3, max_tokens=512),
        BertsConfig(encoder="gte", num_layers=3, overlap=64),
        BertsConfig(
            encoder="gte",
            num_layers=3,
            rescale_with_baseline=True,
            baseline_path=str(baseline_file),
        ),
    ]
    assert len({berts_config_hash(config, "ru") for config in variants} | {ru}) == len(
        variants
    ) + 1


# -- H9-D6: idf-веса -----------------------------------------------------------


def test_idf_requires_table_and_gte() -> None:
    with pytest.raises(InvalidConfigError, match="idf_table"):
        resolve_berts_config(BertsConfig(encoder="gte", num_layers=1, weighting="idf"), "ru")
    with pytest.raises(InvalidConfigError, match="weighting"):
        resolve_berts_config(BertsConfig(encoder="gte", num_layers=1, weighting="tf"), "ru")
    with pytest.raises(InvalidConfigError, match="idf weighting"):
        resolve_berts_config(BertsConfig(num_layers=19, weighting="idf"), "en")


def test_idf_table_in_cache_identity(tmp_path: Path) -> None:
    table_a = tmp_path / "idf-a.json"
    table_a.write_text('{"3": 100.0}', encoding="utf-8")
    table_b = tmp_path / "idf-b.json"
    table_b.write_text('{"3": 1.0, "4": 50.0}', encoding="utf-8")
    base = BertsConfig(encoder="gte", num_layers=3)
    with_idf = BertsConfig(encoder="gte", num_layers=3, weighting="idf", idf_table=str(table_a))
    with_other = BertsConfig(
        encoder="gte", num_layers=3, weighting="idf", idf_table=str(table_b)
    )
    hashes = {
        berts_config_hash(base, "ru"),
        berts_config_hash(with_idf, "ru"),
        berts_config_hash(with_other, "ru"),
    }
    assert len(hashes) == 3


def test_idf_weighting_through_compute_metrics(
    gte_env: GteEnv, tmp_path: Path
) -> None:
    """Редкий токен с высоким idf меняет F1 по сравнению с uniform."""
    table = tmp_path / "idf.json"
    # токенизатор-имитатор: 'a' → id 3
    table.write_text('{"3": 100.0}', encoding="utf-8")
    uniform_config = BertsConfig(encoder="gte", num_layers=3)
    idf_config = BertsConfig(
        encoder="gte", num_layers=3, weighting="idf", idf_table=str(table)
    )
    uniform = metrics.compute_metrics(
        "a b",
        "a c",
        "en",
        metrics=("bertscore",),
        berts_config=uniform_config,
        cache_dir=tmp_path,
    )
    weighted = metrics.compute_metrics(
        "a b",
        "a c",
        "en",
        metrics=("bertscore",),
        berts_config=idf_config,
        cache_dir=tmp_path,
    )
    assert uniform["bertscore"] == pytest.approx(0.5)
    # P = 100/101, R = 100/101 → F1 = 100/101 (как в тесте окон)
    assert weighted["bertscore"] == pytest.approx(100 / 101)


def test_idf_cache_invalidated_by_table_content(
    gte_env: GteEnv, tmp_path: Path
) -> None:
    table = tmp_path / "idf.json"
    table.write_text('{"3": 100.0}', encoding="utf-8")
    config = BertsConfig(
        encoder="gte", num_layers=3, weighting="idf", idf_table=str(table)
    )
    metrics.compute_metrics(
        "a b", "a c", "en", metrics=("bertscore",), berts_config=config, cache_dir=tmp_path
    )
    encoder = gte_env.encoder
    calls_before = encoder.model.forward_calls
    table.write_text('{"3": 5.0, "4": 5.0}', encoding="utf-8")  # иной файл
    metrics.compute_metrics(
        "a b", "a c", "en", metrics=("bertscore",), berts_config=config, cache_dir=tmp_path
    )
    assert encoder.model.forward_calls > calls_before


# -- BGE-M3 (H9: альтернативный энкодер) --------------------------------------


def test_bge_resolution_defaults() -> None:
    from itersum.evaluation.gte import BGE_LIMIT, BGE_MODEL, BGE_REVISION

    resolved = resolve_berts_config(BertsConfig(encoder="bge-m3", num_layers=7), "en")
    assert resolved.model == BGE_MODEL
    assert resolved.revision == BGE_REVISION
    assert resolved.max_tokens == BGE_LIMIT
    assert resolved.encoder == "bge-m3"
    assert resolved.num_layers == 7


def test_bge_layer_range_and_model_restriction() -> None:
    with pytest.raises(InvalidConfigError, match="num_layers"):
        resolve_berts_config(BertsConfig(encoder="bge-m3", num_layers=25), "en")
    with pytest.raises(InvalidConfigError, match="model"):
        resolve_berts_config(
            BertsConfig(encoder="bge-m3", model="bert-base-uncased", num_layers=1),
            "en",
        )
    with pytest.raises(InvalidConfigError, match="num_layers"):
        resolve_berts_config(BertsConfig(encoder="bge-m3"), "en")


def test_bge_hash_differs_from_gte() -> None:
    gte = berts_config_hash(BertsConfig(encoder="gte", num_layers=1), "ru")
    bge = berts_config_hash(BertsConfig(encoder="bge-m3", num_layers=1), "ru")
    assert gte != bge


def test_bge_routes_through_windowed_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """encoder='bge-m3' использует тот же оконный путь, что и GTE."""
    encoder = make_encoder(layer=3)
    loads: list[tuple[str, int]] = []

    def fake_load(revision: str, layer: int, precision: str) -> Any:
        loads.append((revision, layer))
        assert precision == "fp32"
        return encoder

    monkeypatch.setattr(metrics, "_SCORERS", {})
    monkeypatch.setattr(metrics, "_GTE_ENCODERS", {})
    monkeypatch.setattr(metrics, "load_gte_encoder", lambda **kw: fake_load(**kw))
    monkeypatch.setattr(metrics, "load_bge_encoder", fake_load)
    result = metrics.compute_metrics(
        "a b",
        "a c",
        "en",
        metrics=("bertscore",),
        berts_config=BertsConfig(encoder="bge-m3", num_layers=3),
        cache_dir=tmp_path,
    )
    assert result["bertscore"] == pytest.approx(0.5)
    assert loads == [("5617a9f61b028005a4858fdac845db406aefb181", 3)]


# -- routing and cache behaviour in compute_metrics --------------------------


@pytest.fixture()
def gte_env(monkeypatch: pytest.MonkeyPatch) -> GteEnv:
    encoder = make_encoder(layer=3)
    loads: list[int] = []

    def fake_load(revision: str, layer: int, precision: str) -> Any:
        loads.append(layer)
        assert precision == "fp32"
        return encoder

    monkeypatch.setattr(metrics, "_SCORERS", {})
    monkeypatch.setattr(metrics, "_GTE_ENCODERS", {})
    monkeypatch.setattr(metrics, "load_gte_encoder", fake_load)
    return GteEnv(encoder=encoder, loads=loads)


def test_gte_layer_zero_not_collapsed(gte_env: GteEnv, tmp_path: Path) -> None:
    """Регрессия: num_layers=0 — валидный слой (выход эмбеддингов); ранняя
    версия сворачивала его в 12 через ``num_layers or 12``."""
    metrics.compute_metrics(
        "a b",
        "a c",
        "en",
        metrics=("bertscore",),
        berts_config=BertsConfig(encoder="gte", num_layers=0),
        cache_dir=tmp_path,
    )
    metrics.compute_metrics(
        "a b",
        "a c",
        "en",
        metrics=("bertscore",),
        berts_config=BertsConfig(encoder="gte", num_layers=3),
        cache_dir=tmp_path,
    )
    assert gte_env.loads == [0, 3]


def test_gte_routes_through_windowed_path(gte_env: GteEnv, tmp_path: Path) -> None:
    config = BertsConfig(encoder="gte", num_layers=3, max_tokens=512)
    # 511 content tokens + 2 specials = 513 > 512 → windowed (H9-D4: 512/513)
    candidate = " ".join(f"c{i}" for i in range(1, 512))
    result = metrics.compute_metrics(
        candidate,
        "c511",
        "en",
        metrics=("bertscore",),
        berts_config=config,
        cache_dir=tmp_path,
    )
    assert result["bertscore"] == pytest.approx(2 / (511 + 1))
    assert gte_env.loads == [3]


def test_gte_cache_hit_skips_encoder(gte_env: GteEnv, tmp_path: Path) -> None:
    config = BertsConfig(encoder="gte", num_layers=3)
    result = metrics.compute_metrics(
        "a b", "a c", "ru", metrics=("bertscore",), berts_config=config, cache_dir=tmp_path
    )
    assert result["bertscore"] == pytest.approx(0.5)  # dice({a,b}, {a,c}) = 2/4
    again = metrics.compute_metrics(
        "a b", "a c", "ru", metrics=("bertscore",), berts_config=config, cache_dir=tmp_path
    )
    assert again["bertscore"] == result["bertscore"]
    assert gte_env.loads == [3]  # cached value reused, no reload


def test_gte_cache_invalidated_by_language(gte_env: GteEnv, tmp_path: Path) -> None:
    """The cache identity includes the language: the same pair scored under a
    different language must not reuse the other language's entry (H9-D2)."""
    config = BertsConfig(encoder="gte", num_layers=3)
    metrics.compute_metrics(
        "a b", "a c", "ru", metrics=("bertscore",), berts_config=config, cache_dir=tmp_path
    )
    calls_before = gte_env.encoder.model.forward_calls
    metrics.compute_metrics(
        "a b", "a c", "en", metrics=("bertscore",), berts_config=config, cache_dir=tmp_path
    )
    assert gte_env.encoder.model.forward_calls > calls_before


def test_gte_cache_invalidated_by_revision(gte_env: GteEnv, tmp_path: Path) -> None:
    first = BertsConfig(encoder="gte", num_layers=3, revision="rev-a")
    second = BertsConfig(encoder="gte", num_layers=3, revision="rev-b")
    metrics.compute_metrics(
        "a b", "a c", "en", metrics=("bertscore",), berts_config=first, cache_dir=tmp_path
    )
    calls_before = gte_env.encoder.model.forward_calls
    metrics.compute_metrics(
        "a b", "a c", "en", metrics=("bertscore",), berts_config=second, cache_dir=tmp_path
    )
    assert gte_env.encoder.model.forward_calls > calls_before


def test_gte_overflow_without_windows_raises(gte_env: GteEnv, tmp_path: Path) -> None:
    """Never silently truncate: GTE overflow with windowed=False must raise
    InvalidConfigError carrying both lengths and the limit (H9-D2)."""
    config = BertsConfig(encoder="gte", num_layers=3, max_tokens=512)
    candidate = " ".join(f"c{i}" for i in range(1, 512))  # 511 content → 513 tokens
    for match in ("513", "512"):
        with pytest.raises(InvalidConfigError, match=match):
            metrics.compute_metrics(
                candidate,
                "c1",
                "en",
                metrics=("bertscore",),
                berts_config=config,
                cache_dir=tmp_path,
                windowed=False,
            )


def test_gte_empty_side_scores_zero(gte_env: GteEnv, tmp_path: Path) -> None:
    config = BertsConfig(encoder="gte", num_layers=3)
    result = metrics.compute_metrics(
        "", "x", "en", metrics=("bertscore",), berts_config=config, cache_dir=tmp_path
    )
    assert result["bertscore"] == 0.0


def test_gte_short_pair_windowed_false_ok(gte_env: GteEnv, tmp_path: Path) -> None:
    """With windowed=False a pair that fits the limit is still scored (no
    legacy bert_score fallback for GTE)."""
    config = BertsConfig(encoder="gte", num_layers=3)
    result = metrics.compute_metrics(
        "a b",
        "a c",
        "en",
        metrics=("bertscore",),
        berts_config=config,
        cache_dir=tmp_path,
        windowed=False,
    )
    assert result["bertscore"] == pytest.approx(0.5)
