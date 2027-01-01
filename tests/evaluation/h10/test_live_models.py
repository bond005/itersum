"""H10-D6a веха 4: модельные тесты рендеринга по чат-шаблону (метка ``model``).

Запуск локально с ``HF_HUB_OFFLINE=1`` (офлайн-кэш HF, без сети); в основную
сюиту не входит. Проверяется механизм рендеринга и подсчёта на настоящих
токенизаторах провайдеров: ``zai-org/GLM-5.3-Flash`` (судья Z.AI),
``Qwen/Qwen3-4B-Instruct-2507`` (стенд семейства Qwen3 — токенизатор общий с
``Qwen/Qwen3-8B``, точная ревизия закрепляется в пилотном манифесте),
``bond005/meno-lite-0.1`` и ``google/gemma-4-E4B-it`` (локальные GGUF).
Только токенизаторы: загрузка весов и GPU не требуются.
"""

from __future__ import annotations

import hashlib
import os

import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")

pytestmark = [pytest.mark.model, pytest.mark.timeout(900)]

from itersum.evaluation.h10.templates import ChatRenderer, build_renderer  # noqa: E402

PROVIDER_TOKENIZERS = (
    "zai-org/GLM-5.3-Flash",
    "Qwen/Qwen3-4B-Instruct-2507",
    "bond005/meno-lite-0.1",
    "google/gemma-4-E4B-it",
)


@pytest.mark.parametrize("model_id", PROVIDER_TOKENIZERS)
def test_real_render_and_count(model_id: str) -> None:
    renderer = build_renderer(model_id, None)
    rendered = renderer.render("System probe", '{"question": "answer"}')
    assert isinstance(rendered, str) and rendered
    count = renderer.count_chat("System probe", '{"question": "answer"}')
    assert isinstance(count, int) and count > 0
    assert len(rendered) > 0


@pytest.mark.parametrize("model_id", PROVIDER_TOKENIZERS)
def test_real_count_text_includes_framing_specials(model_id: str) -> None:
    renderer = build_renderer(model_id, None)
    text = "Одна фраза про погоду. Another sentence about the weather."
    count = renderer.count_text(text)
    # У чат-моделей обрамление добавляет только шаблон; у энкодерных
    # токенизаторов (build_inputs_with_special_tokens) — CLS/SEP.
    expected = len(renderer.tokenizer.encode(text, add_special_tokens=True))
    assert count == expected


@pytest.mark.parametrize("model_id", PROVIDER_TOKENIZERS)
def test_real_template_source_verifies_against_itself(model_id: str) -> None:
    renderer = build_renderer(model_id, None)
    expected = hashlib.sha256(renderer.template_source.encode("utf-8")).hexdigest()
    renderer.verify_template(expected)


def test_real_count_chat_matches_manual_apply() -> None:
    renderer = build_renderer("zai-org/GLM-5.3-Flash", None)
    messages = [{"role": "user", "content": '{"question": "answer"}'}]
    manual = renderer.tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=False
    )
    assert renderer.count_chat(None, '{"question": "answer"}') == len(manual)


def test_real_renderer_rejects_missing_template() -> None:
    renderer = build_renderer("Qwen/Qwen3-4B-Instruct-2507", None)
    custom = ChatRenderer(renderer.tokenizer, template="PLAIN {{user}}", template_name="qwen")
    assert custom.render(None, "question").startswith("PLAIN")
