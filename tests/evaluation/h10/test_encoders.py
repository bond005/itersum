"""H10-D5a веха 3: интерфейс адаптеров энкодеров и сверка ревизий (офлайн).

Фейковые адаптеры детерминированы и не трогают torch; реальные загрузчики
проверяются модельными тестами. Ревизии таблицы D5a сверяются с константами
``itersum/evaluation/gte.py`` и таблицей ``BASELINES`` скрипта
``scripts/h9_public_scores.py`` (разбор AST — без импорта pandas).
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from itersum.evaluation.h10.contracts import MODELS, parse_config
from itersum.evaluation.h10.encoders import (
    FakeAdapterFactory,
    FakeHandle,
    applicable,
    load_handle,
)
from itersum.exceptions import InvalidConfigError

REPO = Path(__file__).resolve().parents[3]


def extract_baselines() -> dict[str, tuple[str, str, int]]:
    """Таблица BASELINES из scripts/h9_public_scores.py (литерал, без импорта)."""
    source = (REPO / "scripts" / "h9_public_scores.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "BASELINES":
                    value = ast.literal_eval(node.value)
                    return dict(value)
    raise AssertionError("BASELINES not found in scripts/h9_public_scores.py")


class TestRevisionCrossCheck:
    def test_gte_and_bge_match_evaluation_constants(self):
        from itersum.evaluation.gte import BGE_REVISION, GTE_REVISION

        assert MODELS["gte"].revision == GTE_REVISION
        assert MODELS["bge"].revision == BGE_REVISION
        assert MODELS["gte"].model_id == "Alibaba-NLP/gte-multilingual-base"
        assert MODELS["bge"].model_id == "BAAI/bge-m3"

    def test_legacy_revisions_match_h9_baselines(self):
        baselines = extract_baselines()
        assert set(baselines) == {"mbert", "xlmr", "mnli", "rosberta"}
        for key, (model_id, revision, layer) in baselines.items():
            spec = MODELS[key]
            assert spec.model_id == model_id
            assert spec.revision == revision
            assert layer in spec.fixed

    def test_h9_baseline_layers_are_in_range(self):
        for key, (_, _, layer) in extract_baselines().items():
            low, high = MODELS[key].layers
            assert low <= layer <= high


class TestApplicable:
    def test_language_routing(self):
        assert applicable(parse_config("mnli:19:window"), "en")
        assert not applicable(parse_config("mnli:19:window"), "ru")
        assert applicable(parse_config("rosberta:20:window"), "ru")
        assert not applicable(parse_config("rosberta:20:window"), "en")
        for key in ("gte", "bge", "mbert", "xlmr"):
            assert applicable(parse_config(f"{key}:1:window"), "en")
            assert applicable(parse_config(f"{key}:1:window"), "ru")

    def test_unknown_language(self):
        with pytest.raises(ValueError):
            applicable(parse_config("gte:1:window"), "de")


class TestFakeHandle:
    def test_interface(self):
        handle = FakeAdapterFactory(seed=3).handle("gte")
        assert handle.model_id == MODELS["gte"].model_id
        assert handle.revision == MODELS["gte"].revision
        assert handle.max_length == 8192
        assert handle.layers == (1, 12)
        assert handle.languages == ("en", "ru")
        assert handle.special_token_count() == 2
        ids = handle.tokenize("alpha beta")
        assert len(ids) == 2 and all(isinstance(token, int) for token in ids)

    def test_hidden_states_shape_and_dtype(self):
        handle = FakeAdapterFactory(seed=3).handle("gte")
        encoder = handle.encoder(4)
        hidden = encoder.hidden_states([[2, 3], [4, 5, 6]])
        assert isinstance(hidden, np.ndarray)
        assert hidden.dtype == np.float32
        assert hidden.shape == (2, 3, 4)

    def test_determinism_per_seed(self):
        first = FakeAdapterFactory(seed=11).handle("gte").encoder(2)
        second = FakeAdapterFactory(seed=11).handle("gte").encoder(2)
        assert np.array_equal(
            first.hidden_states([[7]]), second.hidden_states([[7]])
        )

    def test_different_seed_differs(self):
        first = FakeAdapterFactory(seed=11).handle("gte").encoder(2)
        second = FakeAdapterFactory(seed=12).handle("gte").encoder(2)
        assert not np.array_equal(
            first.hidden_states([[7]]), second.hidden_states([[7]])
        )

    def test_peak_bytes_none_on_fakes(self):
        encoder = FakeAdapterFactory(seed=3).handle("bge").encoder(1)
        encoder.hidden_states([[2]])
        assert encoder.last_peak_bytes is None

    def test_layer_validation(self):
        handle = FakeAdapterFactory(seed=3).handle("gte")
        with pytest.raises(InvalidConfigError):
            handle.encoder(0)  # слой вложений исключён (D5a)
        with pytest.raises(InvalidConfigError):
            handle.encoder(13)
        assert handle.encoder(12).layer == 12

    def test_unknown_model_key(self):
        from itersum.evaluation.h10.errors import InvalidInputError

        with pytest.raises(InvalidInputError):
            FakeAdapterFactory(seed=3).handle("nope")


class TestRealLoadingGuards:
    def test_missing_torch_names_the_extra(self, monkeypatch):
        import importlib.util

        monkeypatch.setattr(
            importlib.util, "find_spec", lambda name: None if name == "torch" else object()
        )
        with pytest.raises(ImportError, match=r"itersum\[eval\]"):
            load_handle("gte")
