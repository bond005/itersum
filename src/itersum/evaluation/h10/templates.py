"""H10-D6a milestone 4: chat-template rendering and per-family token counters.

Рендерер строит сообщения ``[system?, user]``, прогоняет их через закреплённый
чат-шаблон с ``add_generation_prompt=True`` и считает токены двумя способами:
``count_chat`` — полный отрисованный запрос (проверка I1 до отправки),
``count_text`` — текст с обрамляющими спецтокенами (ключи ``texts.lengths``,
как ``run.tokenizer_for`` у D5a). Исходник шаблона сверяется с
``chat_template_sha256`` манифеста до первого применения: расхождение —
нарушение целостности. Пакет не импортирует transformers на верхнем уровне;
загрузка ленивая через ``load_provider_tokenizer``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

from itersum.evaluation.h10.errors import IntegrityError, InvalidInputError


class ChatRenderer:
    """Рендер чата и счётчик токенов одного провайдера.

    ``template`` переопределяет собственный ``chat_template`` токенизатора
    (например, кастомный jinja для Qwen3.8 на «Каскаде»). ``template_name``
    попадает в сообщения об ошибках сверки хеша.
    """

    def __init__(
        self,
        tokenizer: Any,
        *,
        template: str | None = None,
        template_name: str = "chat",
    ) -> None:
        if not callable(getattr(tokenizer, "apply_chat_template", None)):
            raise InvalidInputError(
                f"tokenizer for {template_name!r} has no apply_chat_template"
            )
        self.tokenizer = tokenizer
        self._template = template
        self._name = template_name

    @property
    def template_source(self) -> str:
        """Фактически применённый исходник шаблона (Jinja-строка)."""
        if self._template is not None:
            return self._template
        source = getattr(self.tokenizer, "chat_template", None)
        if not isinstance(source, str) or not source:
            raise InvalidInputError(
                f"no chat template available for {self._name!r} "
                "(pin a template artifact in the manifest)"
            )
        return source

    def verify_template(self, expected_sha256: str | None) -> None:
        """Сверить хеш исходника шаблона; ``None`` — сверка не задана."""
        if expected_sha256 is None:
            return
        actual = hashlib.sha256(self.template_source.encode("utf-8")).hexdigest()
        if actual != expected_sha256:
            raise IntegrityError(
                f"chat template hash mismatch for {self._name!r}: "
                f"got {actual}, expected {expected_sha256} (H10-D6a)"
            )

    @staticmethod
    def _messages(system: str | None, user: str) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        if system is not None:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})
        return messages

    def _apply(self, system: str | None, user: str, *, tokenize: bool) -> Any:
        kwargs: dict[str, Any] = {
            "tokenize": tokenize,
            "add_generation_prompt": True,
            "return_dict": False,
        }
        if self._template is not None:
            kwargs["chat_template"] = self._template
        return self.tokenizer.apply_chat_template(self._messages(system, user), **kwargs)

    def render(self, system: str | None, user: str) -> str:
        """Отрисованный запрос строкой (для дымовой сверки с сервером)."""
        rendered = self._apply(system, user, tokenize=False)
        if not isinstance(rendered, str):
            raise InvalidInputError(
                f"chat rendering for {self._name!r} did not return a string"
            )
        return rendered

    def count_chat(self, system: str | None, user: str) -> int:
        """Токены полного отрисованного чата с обрамлением (проверка I1)."""
        ids = self._apply(system, user, tokenize=True)
        if not isinstance(ids, list):
            raise InvalidInputError(
                f"chat rendering for {self._name!r} did not return token ids"
            )
        return len(ids)

    def count_text(self, text: str) -> int:
        """Токены текста плюс обрамляющие спецтокены (``texts.lengths``)."""
        from itersum.evaluation.windows import safe_token_ids

        builder = getattr(self.tokenizer, "build_inputs_with_special_tokens", None)
        if builder is not None:
            specials = len(builder([]))
        else:
            specials = len(list(self.tokenizer.encode("", add_special_tokens=True)))
        return len(safe_token_ids(self.tokenizer, text)) + int(specials)


def load_provider_tokenizer(
    model_id: str, revision: str | None, *, loader: Callable[[str, str | None], Any] | None = None
) -> Any:
    """Токенизатор провайдерной модели на закреплённой ревизии (лениво).

    ``loader`` — для подстановки в офлайн-тестах; по умолчанию —
    ``AutoTokenizer.from_pretrained`` с ``trust_remote_code=False``
    (нужен extra ``itersum[eval]``).
    """
    if loader is not None:
        return loader(model_id, revision)
    from itersum.evaluation.h10.encoders import _check_transformers

    _check_transformers()
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=False)


def build_renderer(
    model_id: str,
    revision: str | None,
    *,
    template_path: Path | None = None,
    template_sha256: str | None = None,
    loader: Callable[[str, str | None], Any] | None = None,
) -> ChatRenderer:
    """Собрать рендерер из записи модели: загрузка, шаблон-артефакт, сверка хеша."""
    tokenizer = load_provider_tokenizer(model_id, revision, loader=loader)
    template: str | None = None
    if template_path is not None:
        try:
            template = template_path.read_text(encoding="utf-8")
        except OSError as exc:
            raise InvalidInputError(f"cannot read chat template {template_path}: {exc}") from exc
    renderer = ChatRenderer(tokenizer, template=template, template_name=model_id)
    renderer.verify_template(template_sha256)
    return renderer
