"""H10-D6a milestone 4: chat-template rendering and per-family token counters.

Офлайн-тесты: фейковый токенизатор с чат-шаблоном вместо transformers; проверки
покрывают форму вызова ``apply_chat_template``, сверку хеша шаблона, подсчёт
чата и текста, а также сборку рендерера с инъектируемым загрузчиком.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest

from itersum.evaluation.h10.errors import IntegrityError, InvalidInputError


class FakeChatTokenizer:
    """Слова → ID по детерминированному хешу; CLS=0, SEP=1; шаблон как у HF.

    ``apply_chat_template`` рендерит строку ``SYS:<system>USR:<user>GEN:``
    (GEN — генерационный промпт) и возвращает либо её токены, либо строку.
    """

    def __init__(self, seed: int = 42, template: str = "SYS:{{system}}USR:{{user}}GEN:") -> None:
        self.chat_template: str | None = template
        self._ids: dict[str, int] = {}
        self._seed = seed
        self.applied: list[tuple[list[dict[str, str]], dict[str, Any]]] = []

    def tokenize(self, text: str) -> list[int]:
        ids: list[int] = []
        for word in text.split():
            if word not in self._ids:
                digest = hashlib.sha256(f"{self._seed}:{word}".encode()).digest()
                self._ids[word] = int.from_bytes(digest[:4], "big") % 2_000_000 + 2
            ids.append(self._ids[word])
        return ids

    def build_inputs_with_special_tokens(self, ids: list[int]) -> list[int]:
        return [0, *ids, 1]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return [0, 1] if add_special_tokens else []
        return ([0, *self.tokenize(text), 1] if add_special_tokens else self.tokenize(text))

    def _render(self, messages: list[dict[str, str]]) -> str:
        system = next((m["content"] for m in messages if m["role"] == "system"), "")
        user = next((m["content"] for m in messages if m["role"] == "user"), "")
        return f"SYS:{system}USR:{user}GEN:"

    def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: Any) -> Any:
        self.applied.append((messages, kwargs))
        rendered = self._render(messages)
        if kwargs.get("tokenize"):
            return self.tokenize(rendered)
        return rendered


class EncoderOnlyTokenizer:
    """Токенизатор без ``build_inputs_with_special_tokens`` — для запасного пути."""

    def __init__(self, seed: int = 7) -> None:
        self.chat_template = "PLAIN:{{user}}"
        self._ids: dict[str, int] = {}
        self._seed = seed

    def tokenize(self, text: str) -> list[int]:
        ids: list[int] = []
        for word in text.split():
            if word not in self._ids:
                digest = hashlib.sha256(f"{self._seed}:{word}".encode()).digest()
                self._ids[word] = int.from_bytes(digest[:4], "big") % 2_000_000 + 2
            ids.append(self._ids[word])
        return ids

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return [0, 1] if add_special_tokens else []
        return ([0, *self.tokenize(text), 1] if add_special_tokens else self.tokenize(text))

    def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: Any) -> Any:
        user = next((m["content"] for m in messages if m["role"] == "user"), "")
        rendered = f"PLAIN:{user}GEN:"
        return self.tokenize(rendered) if kwargs.get("tokenize") else rendered


def make_renderer(**kwargs: Any) -> Any:
    from itersum.evaluation.h10.templates import ChatRenderer

    tokenizer = kwargs.pop("tokenizer", FakeChatTokenizer())
    return ChatRenderer(tokenizer, **kwargs)


def test_render_sends_system_then_user_with_generation_prompt() -> None:
    tokenizer = FakeChatTokenizer()
    renderer = make_renderer(tokenizer=tokenizer)
    rendered = renderer.render("System EN", "User question")
    assert isinstance(rendered, str)
    messages, kwargs = tokenizer.applied[0]
    assert messages == [
        {"role": "system", "content": "System EN"},
        {"role": "user", "content": "User question"},
    ]
    assert kwargs["tokenize"] is False
    assert kwargs["add_generation_prompt"] is True


def test_render_omits_system_when_none() -> None:
    tokenizer = FakeChatTokenizer()
    renderer = make_renderer(tokenizer=tokenizer)
    renderer.render(None, "User question")
    messages = tokenizer.applied[0][0]
    assert messages == [{"role": "user", "content": "User question"}]


def test_render_passes_custom_template_keyword() -> None:
    tokenizer = FakeChatTokenizer()
    custom = "CUSTOM[{{user}}]"
    renderer = make_renderer(tokenizer=tokenizer, template=custom)
    renderer.render(None, "question")
    assert tokenizer.applied[0][1]["chat_template"] == custom


def test_render_rejects_non_string_output() -> None:
    class BrokenTokenizer(FakeChatTokenizer):
        def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: Any) -> Any:
            if not kwargs.get("tokenize"):
                return 42
            return super().apply_chat_template(messages, **kwargs)

    renderer = make_renderer(tokenizer=BrokenTokenizer())
    with pytest.raises(InvalidInputError):
        renderer.render(None, "question")


def test_count_chat_returns_tokenized_length() -> None:
    tokenizer = FakeChatTokenizer()
    renderer = make_renderer(tokenizer=tokenizer)
    count = renderer.count_chat("System EN", "User question")
    messages, kwargs = tokenizer.applied[0]
    assert kwargs["tokenize"] is True
    assert kwargs["add_generation_prompt"] is True
    assert kwargs["return_dict"] is False
    expected = tokenizer.tokenize("SYS:System ENUSR:User questionGEN:")
    assert count == len(expected)


def test_count_chat_rejects_string_tokenize_result() -> None:
    class StringyTokenizer(FakeChatTokenizer):
        def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: Any) -> Any:
            return self._render(messages)

    renderer = make_renderer(tokenizer=StringyTokenizer())
    with pytest.raises(InvalidInputError):
        renderer.count_chat(None, "question")


def test_count_text_counts_content_plus_specials() -> None:
    renderer = make_renderer()
    text = "one two three"
    count = renderer.count_text(text)
    tokenizer = renderer.tokenizer
    assert count == len(tokenizer.tokenize(text)) + 2


def test_count_text_falls_back_to_encode_specials() -> None:
    tokenizer = EncoderOnlyTokenizer()
    renderer = make_renderer(tokenizer=tokenizer)
    text = "one two"
    assert renderer.count_text(text) == len(tokenizer.tokenize(text)) + 2


def test_template_source_custom_wins_over_tokenizer() -> None:
    custom = "CUSTOM[{{user}}]"
    renderer = make_renderer(template=custom)
    assert renderer.template_source == custom


def test_template_source_missing_rejected() -> None:
    tokenizer = FakeChatTokenizer()
    tokenizer.chat_template = None
    renderer = make_renderer(tokenizer=tokenizer)
    with pytest.raises(InvalidInputError):
        _ = renderer.template_source


def test_verify_template_accepts_none_and_match() -> None:
    renderer = make_renderer()
    renderer.verify_template(None)
    expected = hashlib.sha256(renderer.template_source.encode("utf-8")).hexdigest()
    renderer.verify_template(expected)


def test_verify_template_mismatch_is_integrity_error() -> None:
    renderer = make_renderer(template_name="qwen3")
    with pytest.raises(IntegrityError, match="qwen3"):
        renderer.verify_template("f" * 64)


def test_build_renderer_loads_tokenizer_and_template_file(tmp_path: Path) -> None:
    from itersum.evaluation.h10.templates import build_renderer

    calls: list[tuple[str, str | None]] = []
    template_file = tmp_path / "custom.jinja"
    template_file.write_text("CUSTOM[{{user}}]", encoding="utf-8")

    def loader(model_id: str, revision: str | None) -> Any:
        calls.append((model_id, revision))
        return FakeChatTokenizer()

    renderer = build_renderer(
        "Qwen/Qwen3-8B",
        "abc123",
        template_path=template_file,
        template_sha256=hashlib.sha256(b"CUSTOM[{{user}}]").hexdigest(),
        loader=loader,
    )
    assert calls == [("Qwen/Qwen3-8B", "abc123")]
    assert renderer.template_source == "CUSTOM[{{user}}]"


def test_build_renderer_template_hash_mismatch(tmp_path: Path) -> None:
    from itersum.evaluation.h10.templates import build_renderer

    template_file = tmp_path / "custom.jinja"
    template_file.write_text("CUSTOM[{{user}}]", encoding="utf-8")

    def loader(model_id: str, revision: str | None) -> Any:
        return FakeChatTokenizer()

    with pytest.raises(IntegrityError):
        build_renderer(
            "Qwen/Qwen3-8B",
            "abc123",
            template_path=template_file,
            template_sha256="f" * 64,
            loader=loader,
        )


def test_load_provider_tokenizer_uses_injected_loader() -> None:
    from itersum.evaluation.h10.templates import load_provider_tokenizer

    calls: list[tuple[str, str | None]] = []

    def loader(model_id: str, revision: str | None) -> Any:
        calls.append((model_id, revision))
        return object()

    tokenizer = load_provider_tokenizer("zai-org/GLM-5.3-Flash", "rev1", loader=loader)
    assert tokenizer is not None
    assert calls == [("zai-org/GLM-5.3-Flash", "rev1")]
