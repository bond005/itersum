"""H9-D2: GTE BERTScore encoder adapter (lazy `[eval]` dependency).

``Alibaba-NLP/gte-multilingual-base`` (revision
``9bbca17d9273fd0d03d5725c7a4b0f6b45142062``) provides an 8,192-token context
window; its model configuration uses ``model_type="new"`` with a custom
architecture, so it is loaded through the vendored, reviewed implementation in
``itersum.evaluation.vendor.new_impl`` — never through ``trust_remote_code``.
The adapter exposes per-token hidden states of a selected layer (index 0 is
the embedding output, layers 1..12 follow) in evaluation mode without
gradients and without sentence pooling.

Импорты torch/transformers ленивые: модуль безопасно импортируется в базовой
установке, а ошибка называет extra ``itersum[eval]`` (H9-D2).
"""

from __future__ import annotations

import importlib.util
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from itersum.evaluation.windows import GTE_NUM_LAYERS, safe_token_ids
from itersum.exceptions import InvalidConfigError

GTE_MODEL = "Alibaba-NLP/gte-multilingual-base"
# Pinned by H9-D2; verified against the HF repository sha on 2026-12-31.
GTE_REVISION = "9bbca17d9273fd0d03d5725c7a4b0f6b45142062"
# Model configuration (config.json) and model card: 8,192; the tokenizer
# advertises 32,768 — the adapter must cap at the model limit (H9-D2).
GTE_LIMIT = 8192
# GTE_NUM_LAYERS импортирован из windows (общая константа 0..12).


def _load_torch() -> Any:
    if importlib.util.find_spec("torch") is None:
        raise ImportError(
            "GTE BERTScore requires the itersum[eval] extra: "
            "pip install 'itersum[eval]'"
        )
    import torch

    return torch


def _load_transformers() -> Any:
    if importlib.util.find_spec("transformers") is None:
        raise ImportError(
            "GTE BERTScore requires the itersum[eval] extra: "
            "pip install 'itersum[eval]'"
        )
    import transformers

    return transformers


@dataclass(frozen=True)
class GteEncoderConfig:
    """Параметры загрузки GTE-энкодера (H9-D2).

    ``layer`` — номер слоя скрытых состояний: 0 — выход эмбеддингов,
    1..12 — слои трансформера. ``precision="fp32"`` — единственный
    поддерживаемый режим (расчёт совпадения должен воспроизводиться).
    ``device`` — устройство вычислений (не входит в кэш-идентичность:
    fp32-значения от устройства не зависят).
    """

    revision: str = GTE_REVISION
    layer: int = 12
    precision: str = "fp32"
    device: str = "cpu"


class WindowedEncoder:
    """Оконный энкодер BERTScore: ID, маски и векторы токенов выбранного слоя.

    Используется для GTE (вендорный ``new-impl``) и BGE-M3 (стандартный
    XLM-RoBERTa); интерфейс один: ``encode_ids``/``encode_ids_layers`` для
    готовых оконных ID и ``encode`` по контракту H9-D2.
    """

    def __init__(
        self, model: Any, tokenizer: Any, config: GteEncoderConfig
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.config = config

    @property
    def device(self) -> str:
        """Устройство тензоров модели (для создания батчей на нём же)."""
        parameters = getattr(self.model, "parameters", None)
        if parameters is not None:
            parameter = next(parameters(), None)
            if parameter is not None:
                return str(parameter.device)
        return self.config.device

    @property
    def special_token_count(self) -> int:
        """Число спецтокенов одной стороны (CLS + SEP): бюджет содержимого
        окна равен лимиту минус это число (H9-D2). Работает и с медленным
        токенизатором (без ``build_inputs_with_special_tokens``)."""
        builder = getattr(self.tokenizer, "build_inputs_with_special_tokens", None)
        if builder is not None:
            return len(builder([]))
        encoded = list(self.tokenizer.encode("", add_special_tokens=True))
        return len(encoded)

    def encode_ids(self, batch_ids: Sequence[Sequence[int]]) -> Any:
        """Векторы выбранного слоя для готовых списков ID (со спецтокенами).

        Батч паддится до максимума; паддинг сохраняется в выходе — вызывающий
        сам выбирает строки. Режим оценки, без градиентов (H9-D2).
        """
        torch = _load_torch()
        padded, mask = self._pad(batch_ids)
        with torch.inference_mode():
            output = self.model(
                input_ids=padded, attention_mask=mask, output_hidden_states=True
            )
        hidden = output.hidden_states[self.config.layer]
        if self.config.precision == "fp32":
            hidden = hidden.float()
        return hidden

    def encode_ids_layers(self, batch_ids: Sequence[Sequence[int]]) -> list[Any]:
        """Все скрытые состояния за один проход — для свипа выбора слоя (H9-D3).

        Один forward с ``output_hidden_states=True``; возвращается список
        тензоров ``(batch, max_len, dim)`` в fp32: индекс 0 — выход
        эмбеддингов, далее — слои (у GTE их 12, у BGE-M3 — 24).
        """
        torch = _load_torch()
        padded, mask = self._pad(batch_ids)
        with torch.inference_mode():
            output = self.model(
                input_ids=padded, attention_mask=mask, output_hidden_states=True
            )
        hidden = list(output.hidden_states)
        if self.config.precision == "fp32":
            hidden = [layer.float() for layer in hidden]
        return hidden

    def encode(
        self, texts: Sequence[str]
    ) -> tuple[list[list[int]], list[list[int]], Any]:
        """Спецификационный контракт H9-D2: ``(ids, masks, vectors)``.

        ``ids`` — ID содержательных токенов без спецсимволов, ``masks`` —
        единичные маски по числу токенов, ``vectors`` — векторы выбранного
        слоя по токенам в исходном порядке (без CLS/SEP и паддинга).
        """
        ids = [list(safe_token_ids(self.tokenizer, text)) for text in texts]
        masks = [[1] * len(row) for row in ids]
        batch = [list(self._with_specials(row)) for row in ids]
        hidden = self.encode_ids(batch)
        vectors = [
            hidden[index, 1 : 1 + len(row)]
            for index, row in enumerate(ids)
        ]
        return ids, masks, vectors

    def _with_specials(self, ids: Sequence[int]) -> list[int]:
        builder = getattr(self.tokenizer, "build_inputs_with_special_tokens", None)
        if builder is not None:
            return list(builder(list(ids)))
        # Медленный токенизатор: CLS спереди, SEP сзади (fallback E3-D5).
        cls = (
            self.tokenizer.cls_token_id
            if self.tokenizer.cls_token_id is not None
            else self.tokenizer.bos_token_id
        )
        sep = (
            self.tokenizer.sep_token_id
            if self.tokenizer.sep_token_id is not None
            else self.tokenizer.eos_token_id
        )
        return [cls, *list(ids), sep]

    def _pad(self, batch_ids: Sequence[Sequence[int]]) -> tuple[Any, Any]:
        torch = _load_torch()
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            raise InvalidConfigError("GTE tokenizer has no pad token")
        width = max(len(row) for row in batch_ids)
        padded = torch.full(
            (len(batch_ids), width), pad_id, dtype=torch.long, device=self.device
        )
        mask = torch.zeros(
            (len(batch_ids), width), dtype=torch.long, device=self.device
        )
        for index, row in enumerate(batch_ids):
            padded[index, : len(row)] = torch.as_tensor(
                row, dtype=torch.long, device=self.device
            )
            mask[index, : len(row)] = 1
        return padded, mask


def _load_tokenizer_class() -> Any:
    """Класс токенизатора: явный ``XLMRobertaTokenizer`` из ``tokenizer_config.json``
    (``tokenizer_class``) — без Auto*-машинерии и сетевого кода. Отдельная
    функция — для подмены в офлайн-тестах."""
    from transformers import XLMRobertaTokenizer

    return XLMRobertaTokenizer


def _load_new_model() -> Any:
    """Вендорный класс модели (отдельная функция — для подмены в тестах)."""
    from itersum.evaluation.vendor.new_impl import NewModel

    return NewModel


def _default_device() -> str:
    """GPU при наличии, иначе CPU (значения fp32 от устройства не зависят)."""
    torch = _load_torch()
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_gte_encoder(
    revision: str = GTE_REVISION,
    layer: int = 12,
    precision: str = "fp32",
    model_name: str = GTE_MODEL,
    device: str | None = None,
) -> WindowedEncoder:
    """Загрузить закреплённую ревизию GTE-энкодера (лениво, `[eval]`).

    Используется проверенный вендорный ``NewModel`` — сетевой код
    (``trust_remote_code``) не выполняется никогда (H9-D2).
    """
    if not 0 <= layer <= GTE_NUM_LAYERS:
        raise InvalidConfigError(
            f"GTE layer: {layer}; expected 0..{GTE_NUM_LAYERS} "
            "(0 = embedding output, 1..12 = transformer layers)"
        )
    if precision != "fp32":
        raise InvalidConfigError(f"GTE precision: {precision!r}; expected 'fp32'")

    torch = _load_torch()
    _load_transformers()

    model = _load_new_model().from_pretrained(
        model_name,
        revision=revision,
        torch_dtype=torch.float32 if precision == "fp32" else None,
    )
    model.eval()
    _repair_non_persistent_buffers(model, torch)
    model.to(device if device is not None else _default_device())
    tokenizer = _load_tokenizer_class().from_pretrained(model_name, revision=revision)
    config = GteEncoderConfig(
        revision=revision, layer=layer, precision=precision,
        device=device or _default_device(),
    )
    return WindowedEncoder(model, tokenizer, config)


# BGE-M3 (H9: альтернативный энкодер — стандартный XLM-RoBERTa, MIT).
BGE_MODEL = "BAAI/bge-m3"
# Пин из HF API на 31.12.2026 (sha репозитория).
BGE_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
BGE_LIMIT = 8192
BGE_NUM_LAYERS = 24


def load_bge_encoder(
    revision: str = BGE_REVISION,
    layer: int = 12,
    precision: str = "fp32",
    model_name: str = BGE_MODEL,
    device: str | None = None,
) -> WindowedEncoder:
    """Загрузить BGE-M3 (XLM-RoBERTa) для оконного BERTScore (H9, лениво).

    Стандартная архитектура: ``AutoModel`` с ``trust_remote_code=False``,
    без вендорного кода. Скрытые состояния: 0 — выход эмбеддингов,
    1..24 — слои.
    """
    if not 0 <= layer <= BGE_NUM_LAYERS:
        raise InvalidConfigError(
            f"BGE-M3 layer: {layer}; expected 0..{BGE_NUM_LAYERS} "
            "(0 = embedding output, 1..24 = transformer layers)"
        )
    if precision != "fp32":
        raise InvalidConfigError(f"BGE-M3 precision: {precision!r}; expected 'fp32'")

    torch = _load_torch()
    _load_transformers()
    from transformers import AutoModel, AutoTokenizer

    model = AutoModel.from_pretrained(
        model_name,
        revision=revision,
        torch_dtype=torch.float32 if precision == "fp32" else None,
        trust_remote_code=False,
    )
    model.eval()
    model.to(device if device is not None else _default_device())
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
    config = GteEncoderConfig(
        revision=revision, layer=layer, precision=precision,
        device=device or _default_device(),
    )
    return WindowedEncoder(model, tokenizer, config)


# Историческое имя (совместимость тестов и вызовов).
GteEncoder = WindowedEncoder


def _repair_non_persistent_buffers(model: Any, torch: Any) -> None:
    """Восстановить несохраняемые буферы после загрузки весов.

    fast-init transformers 5.x пересоздаёт non-persistent буферы через
    ``torch.empty`` — после ``from_pretrained`` ``embeddings.position_ids``
    и rope-кэши (``inv_freq``, ``cos_cached``, ``sin_cached``) содержат
    неинициализированный мусор (проверено на transformers 5.27.1: значения
    случайны от прогона к прогону). Адаптер пересоздаёт их детерминированно:
    позиции 0..max_position_embeddings-1 и rope-кэш через штатный
    ``_init_rope`` конфигурации (H9-D2).
    """
    max_positions = int(model.config.max_position_embeddings)
    model.embeddings.register_buffer(
        "position_ids",
        torch.arange(max_positions, dtype=torch.long),
        persistent=False,
    )
    model.embeddings._init_rope(model.config)
