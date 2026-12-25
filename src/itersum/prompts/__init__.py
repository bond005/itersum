"""RU/EN prompt templates with custom overrides (spec v1.4 §7.5, B2)."""

from __future__ import annotations

from itersum.exceptions import InvalidConfigError

KINDS: tuple[str, ...] = ("system", "leaf", "final")

# Words per token for deriving the target summary length (B2).
WORDS_PER_TOKEN = 0.75

DEFAULT_TEMPLATES: dict[str, dict[str, str]] = {
    "en": {
        "system": (
            "You are a professional summarizer. Produce concise, faithful summaries "
            "that keep all key facts, named entities and numbers."
        ),
        "leaf": (
            "Summarize part {part} of {total} of a long document ({position} of the document) "
            "in about {target_words} words. Keep key facts, named entities and numbers; "
            "drop redundant detail.\n\n{text}"
        ),
        "final": (
            "Synthesize the following intermediate summaries of one document into a single "
            "coherent summary in about {target_words} words. Merge and restructure their "
            "content; do not list the parts.\n\n{text}"
        ),
    },
    "ru": {
        "system": (
            "Вы — профессиональный редактор. Составляйте краткие и точные аннотации, "
            "сохраняя все ключевые факты, имена и числа."
        ),
        "leaf": (
            "Суммаризируйте часть {part} из {total} длинного документа ({position} документа) "
            "примерно в {target_words} слов. Сохраните ключевые факты, имена и числа; "
            "опустите второстепенные детали.\n\n{text}"
        ),
        "final": (
            "Объедините следующие промежуточные аннотации одного документа в единое связное "
            "резюме примерно в {target_words} слов. Слейте и перестройте их содержание; "
            "не перечисляйте части.\n\n{text}"
        ),
    },
}

POSITION_WORDS: dict[str, tuple[str, str, str]] = {
    "en": ("beginning", "middle", "end"),
    "ru": ("начало", "середина", "конец"),
}

# Placeholder values used to compute `usable` at config validation (A2 D1).
# The per-request check (I1) always uses the actual rendering.
REPRESENTATIVE_PARAMS: dict[str, object] = {
    "part": "1",
    "total": "1",
    "position": POSITION_WORDS["en"][0],
    "target_words": 200,
    "text": "",
    "question": "",
}


def render_prompt(
    kind: str,
    lang: str,
    *,
    extra_prompts: dict[str, str] | None = None,
    text: str = "",
    part: int | str = 1,
    total: int | str = 1,
    position: str | None = None,
    target_words: int = 200,
    question: str = "",
) -> str:
    """Render a prompt template of `kind` in `lang`; pure function.

    ``question`` (E10-D1) подставляется как ``{question}``; дефолтные шаблоны
    его не используют, поэтому рендерятся идентично без вопроса.
    """
    if kind not in KINDS:
        raise ValueError(f"unknown prompt kind: {kind!r}")
    if lang not in DEFAULT_TEMPLATES:
        raise ValueError(f"unknown prompt language: {lang!r}")
    if position is None:
        position = POSITION_WORDS[lang][0]
    template = (extra_prompts or {}).get(kind) or DEFAULT_TEMPLATES[lang][kind]
    return template.format(
        part=part,
        total=total,
        position=position,
        target_words=target_words,
        text=text,
        question=question,
    )


def validate_extra_prompts(extra_prompts: dict[str, str] | None) -> None:
    """Reject unknown kinds and templates with invalid placeholders (called from B1)."""
    if not extra_prompts:
        return
    for kind, template in extra_prompts.items():
        if kind not in KINDS:
            raise InvalidConfigError(
                f"extra_prompts: unknown prompt kind {kind!r}; expected one of {KINDS}"
            )
        try:
            template.format(**REPRESENTATIVE_PARAMS)
        except (KeyError, ValueError, IndexError) as exc:
            raise InvalidConfigError(
                f"extra_prompts[{kind!r}]: invalid placeholder in the custom template"
            ) from exc
