"""B2 tests: token counting ladder (A2 D3), budget arithmetic (I1)."""

import importlib
import sys
from typing import Any

import pytest

from itersum.exceptions import BudgetViolationError, InvalidConfigError
from itersum.infra.tokens import (
    TokenCounter,
    compute_usable,
    ensure_budget,
    load_encoding,
)


class FakeTokenizer:
    """Minimal AutoTokenizer substitute: returns three token ids for any text.

    The add_special_tokens contract is enforced: a real tokenizer changes its
    output when the flag is missing, so mutation tests must catch that.
    """

    def __call__(self, text: str, **kwargs: object) -> dict[str, list[int]]:
        assert kwargs.get("add_special_tokens") is False
        return {"input_ids": [1, 2, 3]}

    def decode(self, ids: list[int], **kwargs: object) -> str:
        return " ".join(f"<{token_id}>" for token_id in ids)


@pytest.fixture
def no_transformers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make `import transformers` fail, as in a base install."""
    monkeypatch.setitem(sys.modules, "transformers", None)


class FakeAutoTokenizer:
    """Attribute interface expected from `transformers.AutoTokenizer`."""

    @staticmethod
    def from_pretrained(name: str, **kwargs: object) -> FakeTokenizer:
        return FakeTokenizer()


class FailingAutoTokenizer:
    @staticmethod
    def from_pretrained(name: str, **kwargs: object) -> FakeTokenizer:
        raise OSError("offline")


class FakeTransformers:
    AutoTokenizer: type[FakeAutoTokenizer] = FakeAutoTokenizer


class FailingTransformers:
    AutoTokenizer: type[FailingAutoTokenizer] = FailingAutoTokenizer


@pytest.fixture
def fake_transformers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "transformers", FakeTransformers())


def bundled_len(encoding: str, text: str) -> int:
    """Offline oracle: count via the encodings bundled with the package."""
    return len(load_encoding(encoding).encode(text))


def test_unknown_model_falls_back_to_cl100k_with_warning(no_transformers: None) -> None:
    counter = TokenCounter(model_name="mystery-llm")
    text = "Hello world, this is a token count."
    assert counter.count(text) == bundled_len("cl100k_base", text)
    assert counter.fallback_warning is not None
    assert "mystery-llm" in counter.fallback_warning


def test_known_openai_models_map_to_o200k(no_transformers: None) -> None:
    text = "Hello world, this is a token count."
    for model in ("gpt-4o-mini", "gpt-4.1", "gpt-4.1-mini", "o1-mini", "gpt-5"):
        counter = TokenCounter(model_name=model)
        assert counter.count(text) == bundled_len("o200k_base", text)
        assert counter.fallback_warning is None


def test_known_openai_models_map_to_cl100k(no_transformers: None) -> None:
    text = "Hello world, this is a token count."
    for model in ("gpt-4", "gpt-4-turbo", "gpt-4-32k", "gpt-3.5-turbo"):
        counter = TokenCounter(model_name=model)
        assert counter.count(text) == bundled_len("cl100k_base", text)
        assert counter.fallback_warning is None


def test_gpt4_prefix_does_not_capture_gpt4o(no_transformers: None) -> None:
    assert TokenCounter(model_name="gpt-4o").fallback_warning is None
    assert TokenCounter(model_name="gpt-4").fallback_warning is None
    text = "Hello world, this is a token count."
    assert TokenCounter(model_name="gpt-4o").count(text) == bundled_len("o200k_base", text)
    assert TokenCounter(model_name="gpt-4").count(text) == bundled_len("cl100k_base", text)


def test_bundled_encodings_match_upstream_counts() -> None:
    # Anchors computed with tiktoken 0.9.0 on 2026-12-23; they pin the bundled
    # data against upstream and discriminate cl100k_base from o200k_base.
    anchors = {
        "Hello world": (2, 2),
        "Hello world, this is a token count.": (9, 9),
        "Съешь ещё этих мягких французских булок": (26, 11),
        "Hello, 世界!": (7, 4),
    }
    for text, (cl100k_expected, o200k_expected) in anchors.items():
        assert bundled_len("cl100k_base", text) == cl100k_expected
        assert bundled_len("o200k_base", text) == o200k_expected


def test_counting_never_uses_network(
    monkeypatch: pytest.MonkeyPatch, no_transformers: None
) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("tiktoken.get_encoding must not be called: counting is offline")

    monkeypatch.setattr("tiktoken.get_encoding", forbidden)
    counter = TokenCounter(model_name="gpt-4.1-mini")
    assert counter.count("Hello world") == 2


def test_backend_tiktoken_skips_hf_tier(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    real_import_module = importlib.import_module

    def spy(name: str) -> Any:
        calls.append(name)
        return real_import_module(name)

    monkeypatch.setattr(importlib, "import_module", spy)
    counter = TokenCounter(backend="tiktoken", model_name="bert-base-uncased")
    text = "Hello world, this is a token count."
    assert counter.count(text) == bundled_len("cl100k_base", text)
    assert counter.fallback_warning is not None
    assert "transformers" not in calls


def test_backend_hf_without_transformers_raises(no_transformers: None) -> None:
    with pytest.raises(InvalidConfigError, match="transformers"):
        TokenCounter(backend="hf", model_name="org/model").count("text")


def test_backend_auto_without_transformers_falls_to_tiktoken(no_transformers: None) -> None:
    counter = TokenCounter(backend="auto", tokenizer_name="org/model", model_name="gpt-4o-mini")
    text = "Hello world, this is a token count."
    assert counter.count(text) == bundled_len("o200k_base", text)
    assert counter.fallback_warning is None


def test_backend_hf_with_failing_load_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "transformers", FailingTransformers())
    with pytest.raises(InvalidConfigError, match="cannot load"):
        TokenCounter(backend="hf", model_name="org/model").count("text")


def test_backend_hf_uses_hf_tokenizer(fake_transformers: None) -> None:
    counter = TokenCounter(backend="hf", model_name="org/model")
    assert counter.count("any text") == 3
    assert counter.fallback_warning is None


def test_backend_auto_uses_hf_when_available(fake_transformers: None) -> None:
    counter = TokenCounter(backend="auto", tokenizer_name="org/model", model_name="gpt-4o-mini")
    assert counter.count("any text") == 3
    assert counter.fallback_warning is None


def test_backend_auto_silently_falls_to_tiktoken_when_hf_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "transformers", FailingTransformers())
    counter = TokenCounter(backend="auto", tokenizer_name="org/model", model_name="gpt-4o-mini")
    text = "Hello world, this is a token count."
    assert counter.count(text) == bundled_len("o200k_base", text)
    assert counter.fallback_warning is None


def test_unknown_backend_raises() -> None:
    with pytest.raises(InvalidConfigError, match="backend"):
        TokenCounter(backend="bogus", model_name="gpt-4o-mini").count("text")


def test_count_is_deterministic(no_transformers: None) -> None:
    counter = TokenCounter(model_name="gpt-3.5-turbo")
    first = counter.count("Hello world, this is a token count.")
    assert counter.count("Hello world, this is a token count.") == first


def test_ensure_budget_allows_equality() -> None:
    ensure_budget(prompt_tokens=512, max_input_tokens=1024, max_completion_tokens=512)


def test_ensure_budget_one_token_over_raises() -> None:
    with pytest.raises(BudgetViolationError) as exc_info:
        ensure_budget(prompt_tokens=513, max_input_tokens=1024, max_completion_tokens=512)
    message = str(exc_info.value)
    assert "513" in message and "512" in message and "1024" in message


def test_compute_usable() -> None:
    assert compute_usable(2048, 512, 100, 200) == 1236


def test_truncate_tiktoken_prefix_and_bounds(no_transformers: None) -> None:
    counter = TokenCounter(model_name="gpt-4o-mini")
    text = "one two three four five"
    assert counter.truncate(text, 3) == "one two three"
    assert counter.count(counter.truncate(text, 3)) == 3
    assert counter.truncate(text, 2) == "one two"
    assert counter.truncate(text, 0) == ""
    assert counter.truncate(text, 100) == text  # round-trips for tiktoken


def test_truncate_hf_uses_same_tokenizer(fake_transformers: None) -> None:
    counter = TokenCounter(backend="hf", model_name="org/model")
    assert counter.truncate("any text", 2) == "<1> <2>"
    # Короткий текст возвращается без перекодирования: round-trip декодера
    # менял бы пробельные символы и ломал побайтовое совпадение веток (E8).
    assert counter.truncate("any\t text \n", 5) == "any\t text \n"
