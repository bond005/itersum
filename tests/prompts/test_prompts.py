"""B2 tests: RU/EN prompt templates and custom overrides."""

import pytest

from itersum.exceptions import InvalidConfigError
from itersum.prompts import (
    DEFAULT_TEMPLATES,
    POSITION_WORDS,
    REPRESENTATIVE_PARAMS,
    render_prompt,
    validate_extra_prompts,
)


def test_render_leaf_en_contains_all_params() -> None:
    rendered = render_prompt(
        "leaf", "en", part=2, total=10, position="middle", text="X"
    )
    for fragment in ("2", "10", "middle", "X"):
        assert fragment in rendered
    assert "words" not in rendered  # B2-D3: никакого встроенного счётчика слов


def test_render_leaf_ru_contains_position_word() -> None:
    rendered = render_prompt("leaf", "ru", part=2, total=10, position="середина", text="X")
    assert "2 из 10" in rendered
    assert "середина" in rendered


def test_position_defaults_to_language_beginning_word() -> None:
    assert POSITION_WORDS["en"][0] in render_prompt("leaf", "en", part=1, total=1, text="X")
    assert POSITION_WORDS["ru"][0] in render_prompt("leaf", "ru", part=1, total=1, text="X")


def test_render_unknown_kind_raises() -> None:
    with pytest.raises(ValueError, match="kind"):
        render_prompt("bogus", "en", text="X")


def test_render_unknown_language_raises() -> None:
    with pytest.raises(ValueError, match="language"):
        render_prompt("leaf", "de", text="X")


def test_representative_params_render_all_default_templates() -> None:
    for templates in DEFAULT_TEMPLATES.values():
        for template in templates.values():
            template.format(**REPRESENTATIVE_PARAMS)


def test_question_block_appears_only_when_provided() -> None:
    # B2-D3: пустой вопрос ничего не добавляет; непустой попадает в системный
    # промпт после инструкции, отделённый двумя переводами строки, без
    # префиксов.
    plain = render_prompt("system", "en")
    assert "Focus on dates." not in plain
    with_question = render_prompt("system", "en", question="Focus on dates.")
    assert "\n\nFocus on dates." in with_question
    assert "Criteria" not in with_question
    ru = render_prompt("system", "ru", question="Пишите формально.")
    assert "\n\nПишите формально." in ru
    assert "Критерии" not in ru


def test_extra_prompts_override_default() -> None:
    rendered = render_prompt(
        "leaf",
        "en",
        extra_prompts={"leaf": "Custom {text} {part}"},
        part=2,
        total=10,
        text="X",
    )
    assert rendered == "Custom X 2"


def test_extra_prompts_validation_accepts_valid_kinds() -> None:
    validate_extra_prompts({"leaf": "Custom {text} {part}", "final": "{text}"})


def test_extra_prompts_validation_accepts_none_and_empty() -> None:
    validate_extra_prompts(None)
    validate_extra_prompts({})


def test_extra_prompts_unknown_kind_raises() -> None:
    with pytest.raises(InvalidConfigError, match="zzz"):
        validate_extra_prompts({"zzz": "{text}"})


def test_extra_prompts_bad_placeholder_raises() -> None:
    with pytest.raises(InvalidConfigError, match="placeholder"):
        validate_extra_prompts({"leaf": "Custom {bad_placeholder}"})


# -- {question} placeholder (E10-D1) --


def test_render_question_placeholder() -> None:
    rendered = render_prompt(
        "leaf",
        "en",
        extra_prompts={"leaf": "Вопрос: {question}\n\n{text}"},
        question="Кто автор?",
        text="X",
    )
    assert "Кто автор?" in rendered
    assert "X" in rendered


def test_render_default_template_ignores_question() -> None:
    default = render_prompt("leaf", "en", text="X")
    with_question = render_prompt("leaf", "en", text="X", question="Кто?")
    assert with_question == default


def test_validate_extra_prompts_accepts_question_placeholder() -> None:
    validate_extra_prompts({"leaf": "Вопрос: {question}\n\n{text} {question}"})
    validate_extra_prompts({"final": "Ответь: {question}\n\n{text}"})
