"""H10-D5a: адаптеры энкодеров и их фейковые двойники (веха 3).

Настоящие адаптеры грузят torch/transformers лениво (extra ``itersum[eval]``):
``gte``/``bge`` — через проверенные загрузчики ``itersum.evaluation.gte``,
четыре прежние модели — ``AutoModel``/``AutoTokenizer`` с
``trust_remote_code=False``. Каждый ``LayerEncoder`` — лёгкое представление
одного слоя поверх общей загруженной модели: ``hidden_states`` отдаёт FP32-
строки NumPy (конвертация один раз на чанк) и фиксирует пиковую память GPU,
``encode_ids`` оставлен для сверки с torch-эталоном windows.py. Фейковая
фабрика детерминирована по seed и не импортирует torch — офлайн-сюита
проходит без весов и сети.
"""

from __future__ import annotations

import hashlib
import importlib.util
from collections.abc import Sequence
from typing import Any, cast

import numpy as np

from itersum.evaluation.h10.contracts import MODELS, ConfigRef, ModelSpec
from itersum.evaluation.h10.errors import InvalidInputError
from itersum.evaluation.windows import safe_token_ids
from itersum.exceptions import InvalidConfigError

FAKE_DIM = 4  # размерность векторов фейкового энкодера (быстро и детерминированно)


def applicable(ref: ConfigRef, language: str) -> bool:
    """Применима ли конфигурация к языку (H10-D5a: mnli — EN, rosberta — RU)."""
    if language not in ("en", "ru"):
        raise ValueError(f"unknown language {language!r} (H10-D5a)")
    return language in ref.languages


def _check_torch() -> None:
    if importlib.util.find_spec("torch") is None:
        raise ImportError(
            "H10 D5a encoders require the itersum[eval] extra: "
            "pip install 'itersum[eval]'"
        )


def _check_transformers() -> None:
    if importlib.util.find_spec("transformers") is None:
        raise ImportError(
            "H10 D5a encoders require the itersum[eval] extra: "
            "pip install 'itersum[eval]'"
        )


def _default_device() -> str:
    _check_torch()
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


class LayerEncoder:
    """Представление одного слоя адаптера: NumPy-строки + torch-эталон."""

    def __init__(self, handle: EncoderHandle, encoder: Any, layer: int) -> None:
        self._handle = handle
        self._encoder = encoder
        self.layer = layer
        self.last_peak_bytes: int | None = None

    @property
    def model_id(self) -> str:
        return self._handle.model_id

    @property
    def revision(self) -> str:
        return self._handle.revision

    @property
    def max_length(self) -> int:
        return self._handle.max_length

    @property
    def layers(self) -> tuple[int, int]:
        return self._handle.layers

    @property
    def languages(self) -> tuple[str, ...]:
        return self._handle.languages

    @property
    def tokenizer(self) -> Any:
        """Токенизатор с ``build_inputs_with_special_tokens`` (для side_plan)."""
        return self._handle.tokenizer

    def tokenize(self, text: str) -> list[int]:
        return self._handle.tokenize(text)

    @property
    def special_token_count(self) -> int:
        """Число обрамляющих спецтокенов (свойство — как у WindowedEncoder)."""
        return self._handle.special_token_count()

    def hidden_states(self, chunk_ids: Sequence[Sequence[int]]) -> np.ndarray[Any, Any]:
        """Скрытые состояния слоя в FP32 NumPy; пиковая память GPU — при наличии."""
        import torch

        device = str(self._encoder.device)
        before: int | None
        before = torch.cuda.max_memory_allocated() if device.startswith("cuda") else None
        tensor = self._encoder.encode_ids(list(chunk_ids))
        if device.startswith("cuda") and before is not None:
            after: int = torch.cuda.max_memory_allocated()
            self.last_peak_bytes = max(0, after - before)
        else:
            self.last_peak_bytes = None
        return cast(np.ndarray[Any, Any], np.asarray(tensor.cpu().numpy(), dtype=np.float32))

    def encode_ids(self, chunk_ids: Sequence[Sequence[int]]) -> Any:
        """Torch-векторы слоя — эталон для сверки с windows.py (модельные тесты)."""
        return self._encoder.encode_ids(list(chunk_ids))


class EncoderHandle:
    """Загруженная модель D5a: общий (модель, токенизатор) и представления слоёв."""

    def __init__(
        self,
        spec: ModelSpec,
        model: Any,
        tokenizer: Any,
        device: str,
        *,
        build_encoder: Any,
    ) -> None:
        self._spec = spec
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self._build_encoder = build_encoder
        self._layers: dict[int, LayerEncoder] = {}

    @property
    def model_id(self) -> str:
        return self._spec.model_id

    @property
    def revision(self) -> str:
        return self._spec.revision

    @property
    def max_length(self) -> int:
        return self._spec.limit

    @property
    def layers(self) -> tuple[int, int]:
        return self._spec.layers

    @property
    def languages(self) -> tuple[str, ...]:
        return self._spec.languages

    def tokenize(self, text: str) -> list[int]:
        return list(safe_token_ids(self.tokenizer, text))

    def special_token_count(self) -> int:
        builder = getattr(self.tokenizer, "build_inputs_with_special_tokens", None)
        if builder is not None:
            return len(builder([]))
        encoded = list(self.tokenizer.encode("", add_special_tokens=True))
        return len(encoded)

    def encoder(self, layer: int) -> LayerEncoder:
        low, high = self._spec.layers
        if not isinstance(layer, int) or isinstance(layer, bool) or not low <= layer <= high:
            raise InvalidConfigError(
                f"{self._spec.key} layer: {layer}; expected {low}..{high} "
                "(layer 0 is the embedding output and is excluded, H10-D5a)"
            )
        if layer not in self._layers:
            self._layers[layer] = LayerEncoder(self, self._build_encoder(self, layer), layer)
        return self._layers[layer]


def _build_windowed(handle: EncoderHandle, layer: int) -> Any:
    """Представление слоя поверх общей модели (общий конфиг-класс H9)."""
    from itersum.evaluation.gte import GteEncoderConfig, WindowedEncoder

    return WindowedEncoder(
        handle.model,
        handle.tokenizer,
        GteEncoderConfig(
            revision=handle.revision,
            layer=layer,
            precision="fp32",
            device=handle.device,
        ),
    )


def load_handle(key: str, device: str | None = None) -> EncoderHandle:
    """Загрузить модель D5a по ключу таблицы (лениво, `itersum[eval]`)."""
    spec = MODELS.get(key)
    if spec is None:
        raise InvalidInputError(f"unknown D5a model key {key!r} (H10-D5a)")
    _check_torch()
    _check_transformers()

    target = device if device is not None else _default_device()
    if key in ("gte", "bge"):
        from itersum.evaluation.gte import load_bge_encoder, load_gte_encoder

        loader = load_gte_encoder if key == "gte" else load_bge_encoder
        first = loader(revision=spec.revision, layer=1, device=target)
        model, tokenizer = first.model, first.tokenizer
    else:
        from transformers import AutoModel, AutoTokenizer

        model = AutoModel.from_pretrained(
            spec.model_id, revision=spec.revision, trust_remote_code=False
        )
        model.eval()
        model.to(target)
        tokenizer = AutoTokenizer.from_pretrained(spec.model_id, revision=spec.revision)
    handle = EncoderHandle(spec, model, tokenizer, target, build_encoder=_build_windowed)
    # Привязка к таблице D5a: первое представление создаёт кэш слоя и проверяет диапазон.
    handle.encoder(spec.layers[0])
    return handle


def load_tokenizer(key: str) -> Any:
    """Только токенизатор D5a по ключу таблицы — без загрузки весов (лениво).

    Для gte/bge — проверенный класс из ``itersum.evaluation.gte`` (тот же,
    что использует энкодер), для прежних моделей — ``AutoTokenizer`` с
    закреплённой ревизией. Нужен для подсчётов ``content + specials``.
    """
    spec = MODELS.get(key)
    if spec is None:
        raise InvalidInputError(f"unknown D5a model key {key!r} (H10-D5a)")
    _check_transformers()
    if key in ("gte", "bge"):
        from itersum.evaluation.gte import _load_tokenizer_class

        return _load_tokenizer_class().from_pretrained(spec.model_id, revision=spec.revision)
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(spec.model_id, revision=spec.revision)


class FakeTokenizer:
    """Детерминированный токенизатор по словам: CLS=0, SEP=1, ID слов ≥ 2."""

    def __init__(self, seed: int) -> None:
        self._ids: dict[str, int] = {}
        self._next = 2
        self._seed = seed

    def tokenize(self, text: str) -> list[int]:
        ids: list[int] = []
        for word in text.split():
            if word not in self._ids:
                digest = hashlib.sha256(f"{self._seed}:{word}".encode()).digest()
                self._ids[word] = int.from_bytes(digest[:4], "big") % 2_000_000 + 2
            ids.append(self._ids[word])
        return ids

    def build_inputs_with_special_tokens(self, ids: Sequence[int]) -> list[int]:
        return [0, *list(ids), 1]


class FakeLayerEncoder:
    """Фейковое представление слоя: векторы токена зависят только от его ID."""

    def __init__(self, parent: FakeHandle, layer: int) -> None:
        self._parent = parent
        self.layer = layer
        self.last_peak_bytes: int | None = None

    @property
    def model_id(self) -> str:
        return self._parent.model_id

    @property
    def revision(self) -> str:
        return self._parent.revision

    @property
    def max_length(self) -> int:
        return self._parent.max_length

    @property
    def layers(self) -> tuple[int, int]:
        return self._parent.layers

    @property
    def languages(self) -> tuple[str, ...]:
        return self._parent.languages

    @property
    def tokenizer(self) -> Any:
        return self._parent.tokenizer

    def tokenize(self, text: str) -> list[int]:
        return self._parent.tokenize(text)

    @property
    def special_token_count(self) -> int:
        return self._parent.special_token_count()

    def hidden_states(self, chunk_ids: Sequence[Sequence[int]]) -> np.ndarray[Any, Any]:
        width = max(len(row) for row in chunk_ids)
        batch = np.zeros((len(chunk_ids), width, FAKE_DIM), dtype=np.float32)
        for index, row in enumerate(chunk_ids):
            for column, token_id in enumerate(row):
                batch[index, column] = self._parent.vector(token_id)
        return cast(np.ndarray[Any, Any], batch)


class FakeHandle:
    """Фейковый хэндл с реквизитами строки таблицы D5a (без torch)."""

    def __init__(self, spec: ModelSpec, seed: int) -> None:
        self._spec = spec
        self._seed = seed
        self.tokenizer = FakeTokenizer(seed)
        self._vectors: dict[int, np.ndarray[Any, Any]] = {}
        self._layers: dict[int, FakeLayerEncoder] = {}

    @property
    def model_id(self) -> str:
        return self._spec.model_id

    @property
    def revision(self) -> str:
        return self._spec.revision

    @property
    def max_length(self) -> int:
        return self._spec.limit

    @property
    def layers(self) -> tuple[int, int]:
        return self._spec.layers

    @property
    def languages(self) -> tuple[str, ...]:
        return self._spec.languages

    def tokenize(self, text: str) -> list[int]:
        return self.tokenizer.tokenize(text)

    def special_token_count(self) -> int:
        return 2

    def vector(self, token_id: int) -> np.ndarray[Any, Any]:
        """Вектор токена зависит только от (seed фабрики, ID токена).

        Отдельный rng на токен: порядок первого появления не влияет на
        значения — одинаковые таблицы всегда дают одинаковые оценки.
        """
        if token_id not in self._vectors:
            self._vectors[token_id] = (
                np.random.default_rng((self._seed, token_id))
                .normal(size=FAKE_DIM)
                .astype(np.float32)
            )
        return self._vectors[token_id]

    def encoder(self, layer: int) -> FakeLayerEncoder:
        low, high = self._spec.layers
        if not isinstance(layer, int) or isinstance(layer, bool) or not low <= layer <= high:
            raise InvalidConfigError(
                f"{self._spec.key} layer: {layer}; expected {low}..{high} "
                "(layer 0 is the embedding output and is excluded, H10-D5a)"
            )
        if layer not in self._layers:
            self._layers[layer] = FakeLayerEncoder(self, layer)
        return self._layers[layer]


class FakeAdapterFactory:
    """Детерминированная фабрика фейковых адаптеров (офлайн-этапы и тесты)."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed

    def handle(self, model_key: str) -> FakeHandle:
        spec = MODELS.get(model_key)
        if spec is None:
            raise InvalidInputError(f"unknown D5a model key {model_key!r} (H10-D5a)")
        return FakeHandle(spec, seed=self.seed ^ (len(model_key) * 2654435761))
