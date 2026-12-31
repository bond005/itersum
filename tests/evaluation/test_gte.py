"""H9-D2: GTE encoder adapter tests — lazy loading, validation, encode contract.

The offline suite uses synthetic fakes; real weights are exercised by the
`model`-marked tests in this module and in test_windows_gte.py.
"""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from itersum.evaluation import gte as gte_module
from itersum.evaluation.gte import (
    GTE_LIMIT,
    GTE_MODEL,
    GTE_REVISION,
    GteEncoder,
    GteEncoderConfig,
    load_gte_encoder,
)
from itersum.exceptions import InvalidConfigError

# -- synthetic tokenizer/model double -------------------------------------


class FakeTokenizer:
    """Integer ids: 0 = CLS, 1 = SEP, 2 = PAD, ≥ 3 words (same scheme as the
    windows tests) — enough to check special-token accounting."""

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.words: list[str] = []
        self.cls_token_id = 0
        self.sep_token_id = 1
        self.pad_token_id: int | None = 2

    def _id(self, word: str) -> int:
        if word not in self.vocab:
            self.vocab[word] = len(self.words) + 3
            self.words.append(word)
        return self.vocab[word]

    def encode(self, text: str, **kwargs: Any) -> list[int]:
        ids = [self._id(word) for word in text.split() if word]
        if kwargs.get("add_special_tokens"):
            return [self.cls_token_id, *ids, self.sep_token_id]
        return ids

    def build_inputs_with_special_tokens(self, ids: list[int]) -> list[int]:
        return [self.cls_token_id, *list(ids), self.sep_token_id]


class OneHotModel:
    """Per-token one-hot vectors; hidden_states[k] carries the scalar k+1 so
    that the selected layer index is observable (0 = embedding output)."""

    def __init__(self, tokenizer: FakeTokenizer) -> None:
        self.tokenizer = tokenizer
        self.forward_calls = 0
        self.last_attention_mask: Any = None

    def eval(self) -> None:
        pass

    def __call__(self, input_ids: Any, attention_mask: Any = None, **kwargs: Any) -> Any:
        import torch

        self.forward_calls += 1
        self.last_attention_mask = attention_mask
        batch, length = input_ids.shape
        size = len(self.tokenizer.words) + 3
        embeddings = torch.zeros(batch, length, size)
        embeddings.scatter_(2, input_ids.unsqueeze(-1), 1.0)
        output = SimpleNamespace()
        output.hidden_states = [(layer + 1) * embeddings for layer in range(13)]
        return output


def make_encoder(layer: int = 12) -> GteEncoder:
    tokenizer = FakeTokenizer()
    model = OneHotModel(tokenizer)
    return GteEncoder(model, tokenizer, GteEncoderConfig(layer=layer))


# -- encoder adapter -------------------------------------------------------


def test_gte_module_imports_without_torch() -> None:
    """The adapter must stay lazy: importing it must not pull torch/transformers
    into a process that never uses GTE (H9-D2: lazy [eval] adapter)."""
    code = (
        "import sys; import itersum.evaluation.gte as g;"
        "print('torch' in sys.modules, 'transformers' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "False False"


def test_special_token_count() -> None:
    encoder = make_encoder()
    assert encoder.special_token_count == 2


def test_encode_ids_pads_ragged_batch_and_keeps_padding() -> None:
    encoder = make_encoder()
    import torch

    batch = [
        encoder.tokenizer.encode("alpha beta", add_special_tokens=True),
        encoder.tokenizer.encode("gamma", add_special_tokens=True),
    ]
    vectors = encoder.encode_ids(batch)
    assert vectors.shape == (2, 4, 6)  # padded to 4 rows; vocab size 6
    assert torch.is_tensor(vectors)
    assert encoder.model.forward_calls == 1
    mask = encoder.model.last_attention_mask
    assert mask is not None
    assert mask[0].tolist() == [1, 1, 1, 1]
    assert mask[1].tolist() == [1, 1, 1, 0]


def test_encode_returns_content_order_ids_masks_vectors() -> None:
    encoder = make_encoder(layer=7)
    ids, masks, vectors = encoder.encode(["alpha beta", "gamma"])
    assert ids == [[3, 4], [5]]
    assert masks == [[1, 1], [1]]
    assert vectors[0].shape == (2, 6)  # one vector per content token, no CLS/SEP
    assert vectors[1].shape == (1, 6)


def test_encode_selected_layer_only() -> None:
    """The layer index selects hidden_states[layer]: 0 = embedding output,
    layers 1..12 are the transformer blocks (H9-D2 numbering check)."""
    encoder = make_encoder(layer=0)
    _, _, vectors = encoder.encode(["x"])
    assert vectors[0][0].tolist() == [0.0, 0.0, 0.0, 1.0]  # one-hot of id 3

    encoder = make_encoder(layer=7)
    _, _, vectors = encoder.encode(["x"])
    assert vectors[0][0].tolist() == [0.0, 0.0, 0.0, 8.0]  # scalar (7 + 1)


# -- load_gte_encoder validation -------------------------------------------


def test_load_validates_layer_range() -> None:
    with pytest.raises(InvalidConfigError, match="layer"):
        load_gte_encoder(layer=13)
    with pytest.raises(InvalidConfigError, match="layer"):
        load_gte_encoder(layer=-1)


def test_load_validates_precision() -> None:
    with pytest.raises(InvalidConfigError, match="precision"):
        load_gte_encoder(precision="fp16")


def test_load_missing_transformers_names_eval_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib

    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    with pytest.raises(ImportError, match="itersum\\[eval\\]"):
        load_gte_encoder()


def test_load_torch_present_but_transformers_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib

    def find_spec(name: str) -> object | None:
        return object() if name == "torch" else None

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
    with pytest.raises(ImportError, match="itersum\\[eval\\]"):
        load_gte_encoder()


class SlowTokenizer(FakeTokenizer):
    """Медленный токенизатор без build_inputs_with_special_tokens (как
    настоящий XLMRobertaTokenizer GTE — H9-D2 fallback)."""

    build_inputs_with_special_tokens = None  # type: ignore[assignment]


def test_slow_tokenizer_specials_and_encode_fallback() -> None:
    tokenizer = SlowTokenizer()
    model = OneHotModel(tokenizer)
    encoder = GteEncoder(model, tokenizer, GteEncoderConfig(layer=3))
    assert encoder.special_token_count == 2
    ids, masks, vectors = encoder.encode(["alpha beta"])
    assert ids == [[3, 4]]
    assert masks == [[1, 1]]
    assert vectors[0].shape == (2, 5)  # content rows only, no CLS/SEP


def test_missing_pad_token_raises() -> None:
    tokenizer = FakeTokenizer()
    tokenizer.pad_token_id = None
    encoder = GteEncoder(OneHotModel(tokenizer), tokenizer, GteEncoderConfig())
    with pytest.raises(InvalidConfigError, match="pad token"):
        encoder.encode_ids([[0, 3, 1]])


def test_non_fp32_config_skips_float_conversion() -> None:
    """Direct construction with precision != 'fp32' skips .float() — the
    branch exists for completeness; load_gte_encoder never produces it."""
    encoder = make_encoder()
    encoder = GteEncoder(encoder.model, encoder.tokenizer, GteEncoderConfig(precision="fp16"))
    _, _, vectors = encoder.encode(["x"])
    assert vectors[0][0].tolist() == [0.0, 0.0, 0.0, 13.0]  # layer 12 → scalar 13


def test_load_passes_revision_and_pinned_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """from_pretrained receives the pinned revision, fp32 dtype and the local
    vendored configuration — no remote code execution (H9-D2)."""
    captured: dict[str, Any] = {}

    class FakeEmbeddings:
        def __init__(self) -> None:
            self.buffers: dict[str, Any] = {}
            self.rope_inited = False

        def register_buffer(self, name: str, tensor: Any, persistent: bool = False) -> None:
            self.buffers[name] = tensor

        def _init_rope(self, config: Any) -> None:
            self.rope_inited = True

    class FakeNewModel:
        @classmethod
        def from_pretrained(cls, name: str, **kwargs: Any) -> Any:
            model = SimpleNamespace(
                eval=lambda: None,
                to=lambda device: None,
                config=SimpleNamespace(num_hidden_layers=12, max_position_embeddings=8192),
                embeddings=FakeEmbeddings(),
            )
            captured.update(model_name=name, kwargs=kwargs, model=model)
            return model

    fake_tokenizer = FakeTokenizer()

    monkeypatch.setattr(
        gte_module,
        "_load_torch",
        lambda: SimpleNamespace(
            float32="fp32",
            long="long",
            arange=lambda n, dtype=None: list(range(n)),
            cuda=SimpleNamespace(is_available=lambda: False),
        ),
    )
    monkeypatch.setattr(gte_module, "_load_transformers", lambda: SimpleNamespace())
    monkeypatch.setattr(
        gte_module,
        "_load_tokenizer_class",
        lambda: SimpleNamespace(
            from_pretrained=staticmethod(lambda *args, **kwargs: fake_tokenizer)
        ),
    )
    monkeypatch.setattr(gte_module, "_load_new_model", lambda: FakeNewModel)

    encoder = load_gte_encoder(revision=GTE_REVISION, layer=5)
    assert encoder.config.layer == 5
    assert captured["model_name"] == GTE_MODEL
    kwargs = captured["kwargs"]
    assert kwargs["revision"] == GTE_REVISION
    assert kwargs["torch_dtype"] == "fp32"
    # non-persistent buffer repair runs after the load (transformers 5.x
    # fast init leaves them uninitialized)
    embeddings = captured["model"].embeddings
    assert "position_ids" in embeddings.buffers
    assert embeddings.rope_inited


def test_constants_recorded_in_spec() -> None:
    assert GTE_MODEL == "Alibaba-NLP/gte-multilingual-base"
    assert GTE_REVISION == "9bbca17d9273fd0d03d5725c7a4b0f6b45142062"
    assert GTE_LIMIT == 8192


# -- model-marked: real weights --------------------------------------------


@pytest.mark.model
def test_real_gte_encoder_layers_and_fp32() -> None:
    """Real weights: selected layer exposed, eval mode, no gradients, and the
    repaired position/rope buffers are deterministic (transformers 5.x fast
    init re-materializes non-persistent buffers with torch.empty)."""
    import torch

    encoder = load_gte_encoder(layer=9)
    ids, masks, vectors = encoder.encode(
        ["Книга лежала на столе.", "The cat sat on the mat."]
    )
    assert len(ids) == 2
    assert all(mask == 1 for mask in masks[0])
    assert vectors[0].shape[1] == 768
    assert vectors[0].dtype == torch.float32
    assert not vectors[0].requires_grad
    # H9-D2: position_ids must be 0..max-1 after the post-load repair
    assert encoder.model.embeddings.position_ids[:6].tolist() == [0, 1, 2, 3, 4, 5]
    rope = encoder.model.embeddings.rotary_emb
    assert float(rope.cos_cached[0, 0]) == pytest.approx(1.0)
    assert float(rope.sin_cached[0, 0]) == pytest.approx(0.0)
    assert float(rope.cos_cached.abs().max()) <= 1.0
    assert float(rope.sin_cached.abs().max()) <= 1.0


@pytest.mark.model
def test_real_gte_tokenizer_limit_recorded() -> None:
    """The tokenizer config advertises 32768 while the model config pins 8192
    (H9-D2): the adapter must cap at the model's 8192, not the tokenizer's."""
    encoder = load_gte_encoder(layer=12)
    assert getattr(encoder.tokenizer, "model_max_length", None) is not None
    assert encoder.model.config.max_position_embeddings == 8192


# -- BGE-M3 (H9: альтернативный энкодер, модель) ------------------------------


@pytest.mark.model
def test_real_bge_encoder_contract() -> None:
    """BGE-M3: стандартный XLM-RoBERTa, 25 скрытых состояний (0 — эмбеддинги),
    fp32, без градиентов, лимит 8192 в конфигурации."""
    import torch

    from itersum.evaluation.gte import BGE_MODEL, load_bge_encoder

    encoder = load_bge_encoder(layer=8)
    ids, masks, vectors = encoder.encode(
        ["Книга лежала на столе.", "The cat sat on the mat."]
    )
    assert len(ids) == 2
    assert vectors[0].shape[1] == 1024
    assert vectors[0].dtype == torch.float32
    assert not vectors[0].requires_grad
    assert encoder.special_token_count == 2
    # фактический конфиг BGE-M3: 8194 позиции (карточка заявляет 8192);
    # оконный лимит H9 остаётся консервативным — 8192.
    assert encoder.model.config.max_position_embeddings == 8194
    assert encoder.model.config.name_or_path == BGE_MODEL
    # все 25 слоёв доступны
    layers = encoder.encode_ids_layers(
        [encoder.tokenizer.encode("text", add_special_tokens=True)]
    )
    assert len(layers) == 25


@pytest.mark.model
def test_real_bge_identical_f1_near_one() -> None:
    from itersum.evaluation.gte import load_bge_encoder
    from itersum.evaluation.windows import windowed_gte_match

    encoder = load_bge_encoder(layer=8)
    text = "Раз, два, три, четыре, пять — вышел зайчик погулять."
    _, _, f1 = windowed_gte_match(text, text, encoder, limit=8192)
    assert f1 == pytest.approx(1.0, abs=1e-4)
