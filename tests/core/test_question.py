"""E10 tests: the {question} passthrough through the engine (E10 example 4)."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx2 as httpx
from tests.helpers import chat_body, make_client_cfg, make_transport

from itersum.config import SummarizerConfig
from itersum.core.summarizer import IterativeSummarizer
from itersum.infra.client import CachedAsyncOpenAI

QA_PACK = {
    "leaf": "Вопрос: {question}. Извлеки факты из части {part} из {total} ({position}):\n\n{text}",
    "final": "Вопрос: {question}. Ответь строго по собранным фактам:\n\n{text}",
}


def make_config(**overrides: object) -> SummarizerConfig:
    values: dict[str, object] = {
        "max_input_tokens": 4096,
        "client": make_client_cfg(),
        "language": "ru",
        "n_candidates": 1,
        "n_candidates_final": 1,
        "extra_prompts": QA_PACK,
    }
    values.update(overrides)
    return SummarizerConfig(**values)  # type: ignore[arg-type]


def make_engine(config: SummarizerConfig, bodies: list[dict[str, Any]]) -> IterativeSummarizer:
    async def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json=chat_body("ОТВЕТ"))

    client = CachedAsyncOpenAI(config.client, http_client=make_transport(handler))
    return IterativeSummarizer(config, client=client)


def user_content(body: dict[str, Any]) -> str:
    return next(message["content"] for message in body["messages"] if message["role"] == "user")


def test_question_reaches_the_final_prompt() -> None:
    bodies: list[dict[str, Any]] = []
    engine = make_engine(make_config(), bodies)
    asyncio.run(engine.summarize("короткий текст документа", question="Кто автор?"))
    assert bodies
    assert "Кто автор?" in user_content(bodies[-1])


def test_question_reaches_leaf_prompts() -> None:
    bodies: list[dict[str, Any]] = []
    engine = make_engine(make_config(), bodies)
    # Длинный текст → иерархия: leaf-промпты каждого чанка несут вопрос.
    long_text = ("Длинный абзац документа со смыслом. " * 400) + "И ещё текст."
    asyncio.run(engine.summarize(long_text, question="Кто автор?"))
    leaf_contents = [user_content(body) for body in bodies[:-1]]
    assert leaf_contents
    assert all("Кто автор?" in content for content in leaf_contents)
    assert "Кто автор?" in user_content(bodies[-1])


def test_without_question_renders_as_before() -> None:
    bodies: list[dict[str, Any]] = []
    engine = make_engine(make_config(), bodies)
    asyncio.run(engine.summarize("короткий текст документа"))
    content = user_content(bodies[-1])
    assert "Вопрос: ." in content  # пустой вопрос — шаблон без подстановки
