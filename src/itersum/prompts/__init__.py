"""RU/EN prompt templates with custom overrides (spec v1.4 §7.5, B2)."""

from __future__ import annotations

from itersum.exceptions import InvalidConfigError

KINDS: tuple[str, ...] = ("system", "leaf", "final")

DEFAULT_TEMPLATES: dict[str, dict[str, str]] = {
    "en": {
        "system": (
            "You are a professional summarizer. Produce concise, faithful summaries "
            "that keep all key facts, named entities and numbers."
            "{instruction}{extension}"
        ),
        "leaf": (
            "Part {part} of {total} ({position} of the document):\n\n{text}"
        ),
        "final": (
            "{text}"
        ),
    },
    "ru": {
        "system": (
            "Вы — профессиональный редактор. Составляйте краткие и точные аннотации, "
            "сохраняя все ключевые факты, имена и числа."
            "{instruction}{extension}"
        ),
        "leaf": (
            "Часть {part} из {total} ({position} документа):\n\n{text}"
        ),
        "final": (
            "{text}"
        ),
    },
}

POSITION_WORDS: dict[str, tuple[str, str, str]] = {
    "en": ("beginning", "middle", "end"),
    "ru": ("начало", "середина", "конец"),
}

# Инструкция прохода, добавляемая в системный промпт (B2-D3): для листовых
# фолдов — «суммаризируй часть», для финального — «объедини в единое резюме».
FOLD_INSTRUCTIONS: dict[str, dict[str, str]] = {
    "en": {
        "leaf": "Summarize each given part of the document.",
        "final": "Synthesize the given parts into one coherent summary.",
    },
    "ru": {
        "leaf": "Суммаризируйте каждую приведённую часть документа.",
        "final": "Объедините приведённые части в единое связное резюме.",
    },
}

# Placeholder values used to compute `usable` at config validation (A2 D1).
# The per-request check (I1) always uses the actual rendering.
REPRESENTATIVE_PARAMS: dict[str, object] = {
    "part": "1",
    "total": "1",
    "position": POSITION_WORDS["en"][0],
    "text": "",
    "question": "",
    "instruction": "",
    "extension": "",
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
    question: str = "",
    instruction: str = "",
) -> str:
    """Render a prompt template of `kind` in `lang`; pure function.

    ``question`` (E10-D1, B2-D3) — пользовательское дополнение: попадает в
    системный промпт после базовой инструкции, отделённое двумя переводами
    строки; пустая строка ничего не добавляет. ``instruction`` — инструкция
    прохода (leaf/final), тоже в системном промпте. Листовой и финальный
    шаблоны несут только рамку с входным текстом.
    """
    if kind not in KINDS:
        raise ValueError(f"unknown prompt kind: {kind!r}")
    if lang not in DEFAULT_TEMPLATES:
        raise ValueError(f"unknown prompt language: {lang!r}")
    if position is None:
        position = POSITION_WORDS[lang][0]
    template = (extra_prompts or {}).get(kind) or DEFAULT_TEMPLATES[lang][kind]
    instruction_block = f"\n\n{instruction}" if instruction.strip() else ""
    extension_block = f"\n\n{question}" if question.strip() else ""
    return template.format(
        part=part,
        total=total,
        position=position,
        text=text,
        question=question,
        instruction=instruction_block,
        extension=extension_block,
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
