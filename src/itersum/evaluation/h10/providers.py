"""H10-D6a milestone 2+4: provider interface, budgeting, retries and fakes.

Провайдер объявляет роль, семейство, ревизию, лимиты контекста и выхода и цену.
Перед каждым вызовом этап считает полный отрисованный вход и резервирует его
плюс максимум выхода по лимитам манифеста (H10-execution D6a). Веха 4
переводит протокол на структурированные сообщения: этап передаёт
``system``/``user`` раздельно, провайдер владеет своим токенизатором и
чат-шаблоном (``count_chat``/``count_text``/``lengths_key``); фиктивные
провайдеры детерминированы по seed, считают символы и не обращаются к сети.
Живые адаптеры — в ``live.py``.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from itersum.evaluation.h10.canonical import canonical_sha256
from itersum.evaluation.h10.errors import BudgetError, InvalidInputError


class TransientFailure(Exception):
    """429, 5xx или тайм-аут 180 с; повтор по D6a с учётом Retry-After."""

    def __init__(self, kind: str, retry_after: float | None = None) -> None:
        super().__init__(kind)
        self.kind = kind
        self.retry_after = retry_after


@dataclass(frozen=True)
class ProviderSpec:
    """Объявленные свойства провайдера из ``models[]`` манифеста."""

    role: str
    family: str
    name: str
    revision: str | None
    provider: str
    context_cap: int
    output_cap: int
    price_per_million: float
    live: bool
    approved: bool


@dataclass(frozen=True)
class Usage:
    """Фактический расход попытки (квитанция)."""

    input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class ProviderResult:
    """Исход попытки; ``ok=False`` означает испорченный вывод или провал."""

    ok: bool
    finish_reason: str
    output: Any
    usage: Usage | None


@dataclass(frozen=True)
class CallFingerprint:
    """Отпечаток запроса: модель, параметры, вид, порядок, лимиты, хеш входа.

    ``template_sha256`` (веха 4) — хеш исходника чат-шаблона, применённого к
    живым вызовам; ``None`` у фейков и офлайн-прогонов.
    """

    role: str
    model: str
    revision: str | None
    parameters: tuple[tuple[str, Any], ...]
    view: int | None
    order: str | None
    limits: tuple[int, int]
    input_sha256: str
    template_sha256: str | None = None

    def digest(self) -> str:
        """SHA-256 канонической формы; порядок параметров не влияет на хеш."""
        payload = {
            "role": self.role,
            "model": self.model,
            "revision": self.revision,
            "parameters": dict(sorted(self.parameters)),
            "view": self.view,
            "order": self.order,
            "limits": list(self.limits),
            "input_sha256": self.input_sha256,
            "template_sha256": self.template_sha256,
        }
        return canonical_sha256(payload)


def reservation_cost(price_per_million: float, input_tokens: int, output_tokens: int) -> float:
    """Стоимость резерва: вход и максимум выхода по цене за миллион токенов."""
    return (input_tokens + output_tokens) * price_per_million / 1_000_000.0


def check_send(context_cap: int, input_tokens: int, max_output_tokens: int) -> None:
    """Инвариант I1: полный отрисованный вход плюс максимум выхода должны
    помещаться в контекст; иначе вызов блокируется до отправки."""
    if not isinstance(input_tokens, int) or isinstance(input_tokens, bool) or input_tokens < 0:
        raise InvalidInputError(f"invalid input_tokens {input_tokens!r}")
    if (
        not isinstance(max_output_tokens, int)
        or isinstance(max_output_tokens, bool)
        or max_output_tokens < 0
    ):
        raise InvalidInputError(f"invalid max_output_tokens {max_output_tokens!r}")
    if input_tokens + max_output_tokens > context_cap:
        raise BudgetError(
            f"input {input_tokens} + max output {max_output_tokens} "
            f"exceeds context {context_cap} (H10-D6a)"
        )


def require_live(spec: ProviderSpec) -> None:
    """Живой вызов требует реализованного адаптера, а платный — утверждения."""
    if not spec.live:
        raise BudgetError(f"live adapter for {spec.name!r} is not implemented (milestone 2)")
    if spec.price_per_million > 0 and not spec.approved:
        raise BudgetError(f"unapproved external expenditure for {spec.name!r} (H10-D6a)")


class TokenBudget:
    """Денежные и токенные лимиты одного прогона; резерв удерживается до
    сверки с квитанцией, недостающая статистика сохраняет резерв."""

    def __init__(
        self,
        *,
        ceiling: float,
        input_cap: int,
        output_cap: int,
        price_per_million: float,
    ) -> None:
        self._ceiling = ceiling
        self._input_cap = input_cap
        self._output_cap = output_cap
        self._price = price_per_million
        self._reserved_input = 0
        self._reserved_output = 0
        self.spent_input = 0
        self.spent_output = 0
        self.spent_money = 0.0

    @property
    def reserved_input(self) -> int:
        return self._reserved_input

    @property
    def reserved_output(self) -> int:
        return self._reserved_output

    def reserve(self, input_tokens: int, max_output_tokens: int) -> None:
        """Зарезервировать вход и максимум выхода; превышение — BudgetError."""
        if self.spent_input + self._reserved_input + input_tokens > self._input_cap:
            raise BudgetError("input token cap exceeded (H10-D6a)")
        if self.spent_output + self._reserved_output + max_output_tokens > self._output_cap:
            raise BudgetError("output token cap exceeded (H10-D6a)")
        extra = reservation_cost(self._price, input_tokens, max_output_tokens)
        reserved_money = reservation_cost(
            self._price, self._reserved_input, self._reserved_output
        )
        if self.spent_money + reserved_money + extra > self._ceiling:
            raise BudgetError("monetary ceiling exceeded (H10-D6a)")
        self._reserved_input += input_tokens
        self._reserved_output += max_output_tokens

    def settle(
        self, input_tokens: int, max_output_tokens: int, actual: Usage | None
    ) -> None:
        """Сверить резерв с квитанцией; ``actual=None`` сохраняет резерв целиком."""
        if actual is None:
            return
        self._reserved_input -= input_tokens
        self._reserved_output -= max_output_tokens
        self.spent_input += actual.input_tokens
        self.spent_output += actual.output_tokens
        self.spent_money += reservation_cost(
            self._price, actual.input_tokens, actual.output_tokens
        )


def with_retries(
    call: Callable[[int], ProviderResult],
    *,
    sleep: Callable[[float], None],
    reserve: Callable[[int], None],
) -> ProviderResult:
    """Политика повторов D6a: 429/5xx/тайм-аут — два повтора через 5 с и 20 с
    (или Retry-After); испорченный вывод — один повтор с удвоенным резервом,
    если ``reserve(1)`` его пропускает, иначе ``failed``."""
    attempt = 0
    while True:
        try:
            reserve(attempt)
        except BudgetError:
            if attempt == 0:
                raise
            return ProviderResult(False, "failed", None, None)
        try:
            result = call(attempt)
        except TransientFailure as exc:
            if attempt >= 2:
                raise BudgetError(
                    f"provider call failed after {attempt} transient failures"
                ) from exc
            if exc.retry_after is not None:
                delay = exc.retry_after
            else:
                delay = 5.0 if attempt == 0 else 20.0
            sleep(delay)
            attempt += 1
            continue
        if result.ok:
            return result
        if attempt == 0:
            attempt = 1
            continue
        return ProviderResult(False, "failed", None, None)


class FakeProvider:
    """Детерминированный фиктивный провайдер: тесты, дымовые прогоны, разработка.

    ``script`` задаёт исходы первых попыток: ``"transient"`` — 429, ``"malformed"`` —
    испорченный вывод; остальные вызовы успешны. Выход зависит от роли, seed и
    хеша входа; цена нулевая; сетевых вызовов нет. Протокол вехи 4: этап
    передаёт ``system``/``user`` раздельно; подсчёт остаётся по символам
    (``count_chat`` — склейка ``system + "\\n\\n" + user``, ``count_text`` —
    длина текста), ``lengths_key="chars"``. ``inputs`` хранит ту же склеенную
    строку, что и в вехе 2.
    """

    def __init__(
        self,
        *,
        role: str = "generator",
        family: str = "fake",
        name: str = "fake",
        revision: str | None = None,
        provider: str = "fake",
        context_cap: int = 8192,
        output_cap: int = 4096,
        price_per_million: float = 0.0,
        seed: int = 42,
        script: Sequence[str] = (),
    ) -> None:
        if role not in ("generator", "translator", "judge"):
            raise InvalidInputError(f"unknown provider role {role!r}")
        self.spec = ProviderSpec(
            role=role,
            family=family,
            name=name,
            revision=revision,
            provider=provider,
            context_cap=context_cap,
            output_cap=output_cap,
            price_per_million=price_per_million,
            live=False,
            approved=False,
        )
        self.seed = seed
        self.script = list(script)
        self.calls: list[tuple[int, str]] = []
        self.inputs: list[tuple[int, str]] = []

    @property
    def lengths_key(self) -> str:
        """Ключ ``texts.lengths`` для фейков: подсчёт по символам (веха 2)."""
        return "chars"

    def count_chat(self, system: str | None, user: str) -> int:
        """Полный вход по символам — та же склейка, что в вехе 2."""
        return len(system) + 2 + len(user) if system is not None else len(user)

    def count_text(self, text: str) -> int:
        """Длина текста по символам."""
        return len(text)

    def __call__(
        self,
        attempt: int,
        fingerprint: CallFingerprint,
        *,
        system: str | None = None,
        user: str = "",
    ) -> ProviderResult:
        rendered = user if system is None else system + "\n\n" + user
        self.calls.append((attempt, fingerprint.input_sha256))
        self.inputs.append((attempt, rendered))
        if attempt < len(self.script):
            step = self.script[attempt]
            if step == "transient":
                raise TransientFailure("429", retry_after=None)
            if step == "malformed":
                return ProviderResult(False, "malformed", None, None)
        value = int(fingerprint.input_sha256[:16], 16)
        if self.spec.role == "generator":
            output: Any = f"fake-answer-{self.seed}-{fingerprint.input_sha256[:8]}-{attempt}"
        elif self.spec.role == "judge":
            output = {"reason": "fake", "score": (value + self.seed + attempt) % 11}
        else:
            output = json.dumps([{"id": "1", "text": "перевод"}], ensure_ascii=False)
        usage = Usage(input_tokens=1 + value % 100, output_tokens=2)
        return ProviderResult(True, "stop", output, usage)
