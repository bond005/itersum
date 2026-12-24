"""B1 tests: the api facade validates before any engine or client contact."""

import asyncio

import pytest

import itersum.api as api_module
from itersum.config import ClientConfig, SummarizerConfig
from itersum.exceptions import EmptyInputError, InvalidConfigError


def make_config() -> SummarizerConfig:
    return SummarizerConfig(max_input_tokens=2048, client=ClientConfig(model="gpt-4o-mini"))


def forbidden_engine(config: SummarizerConfig) -> object:
    raise AssertionError("the engine must not be constructed before validation")


def test_summarize_empty_text_raises_before_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api_module, "_engine", forbidden_engine)
    with pytest.raises(EmptyInputError):
        api_module.summarize("   \n", make_config())


def test_summarize_non_string_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api_module, "_engine", forbidden_engine)
    with pytest.raises(EmptyInputError):
        api_module.summarize(None, make_config())  # type: ignore[arg-type]
    with pytest.raises(EmptyInputError):
        api_module.summarize(42, make_config())  # type: ignore[arg-type]


async def test_summarize_async_empty_text_raises_before_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(api_module, "_engine", forbidden_engine)
    with pytest.raises(EmptyInputError):
        await api_module.summarize_async("   ", make_config())


def test_invalid_config_raises_at_construction(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api_module, "_engine", forbidden_engine)
    with pytest.raises(InvalidConfigError):
        SummarizerConfig(max_input_tokens=100, client=ClientConfig(model="gpt-4o-mini"))


def test_summarize_inside_running_loop_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api_module, "_engine", forbidden_engine)

    async def inner() -> None:
        with pytest.raises(RuntimeError, match="event loop"):
            api_module.summarize("valid text", make_config())

    asyncio.run(inner())


def test_engine_factory_builds_the_summarizer() -> None:
    from itersum.core.summarizer import IterativeSummarizer

    assert isinstance(api_module._engine(make_config()), IterativeSummarizer)
