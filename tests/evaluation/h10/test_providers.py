"""H10-D6a milestone 2: provider interface, budgeting, retries, fakes."""

from __future__ import annotations

from typing import Any

import pytest

from itersum.evaluation.h10.errors import BudgetError, InvalidInputError
from itersum.evaluation.h10.providers import (
    CallFingerprint,
    FakeProvider,
    ProviderResult,
    ProviderSpec,
    TokenBudget,
    TransientFailure,
    Usage,
    check_send,
    require_live,
    reservation_cost,
    with_retries,
)


def spec(**overrides: Any) -> ProviderSpec:
    base: dict[str, Any] = dict(
        role="judge",
        family="fake",
        name="fake-judge",
        revision=None,
        provider="fake",
        context_cap=8192,
        output_cap=4096,
        price_per_million=0.0,
        live=False,
        approved=False,
    )
    base.update(overrides)
    return ProviderSpec(**base)


def fingerprint(
    parameters: tuple[tuple[str, object], ...] = (("temperature", 0.0),),
) -> CallFingerprint:
    return CallFingerprint(
        role="judge",
        model="fake-judge",
        revision=None,
        parameters=parameters,
        view=0,
        order="RC",
        limits=(512, 4096),
        input_sha256="a" * 64,
    )


def test_check_send_blocks_overflow() -> None:
    with pytest.raises(BudgetError):
        check_send(context_cap=8192, input_tokens=4096, max_output_tokens=8192)
    check_send(context_cap=8192, input_tokens=4096, max_output_tokens=4096)


def test_check_send_rejects_invalid_counts() -> None:
    with pytest.raises(InvalidInputError):
        check_send(context_cap=8192, input_tokens=-1, max_output_tokens=10)
    with pytest.raises(InvalidInputError):
        check_send(context_cap=8192, input_tokens=10, max_output_tokens=-2)


def test_reservation_cost_scales_with_price() -> None:
    assert reservation_cost(price_per_million=1000.0, input_tokens=500, output_tokens=500) == 1.0
    assert reservation_cost(price_per_million=0.0, input_tokens=500, output_tokens=500) == 0.0


def test_token_budget_reserve_and_settle() -> None:
    budget = TokenBudget(ceiling=10.0, input_cap=1000, output_cap=1000, price_per_million=1000.0)
    budget.reserve(input_tokens=100, max_output_tokens=100)
    assert budget.reserved_input == 100
    assert budget.reserved_output == 100
    budget.settle(100, 100, actual=Usage(input_tokens=90, output_tokens=80))
    assert budget.reserved_input == 0
    assert budget.reserved_output == 0
    assert budget.spent_input == 90
    assert budget.spent_output == 80
    assert budget.spent_money == pytest.approx(0.17)


def test_missing_usage_retains_reservation() -> None:
    budget = TokenBudget(ceiling=10.0, input_cap=1000, output_cap=1000, price_per_million=1000.0)
    budget.reserve(input_tokens=100, max_output_tokens=100)
    budget.settle(100, 100, actual=None)
    assert budget.reserved_input == 100
    assert budget.reserved_output == 100
    with pytest.raises(BudgetError):
        budget.reserve(input_tokens=901, max_output_tokens=0)


def test_token_budget_caps_input_and_money() -> None:
    budget = TokenBudget(ceiling=1.0, input_cap=100, output_cap=100, price_per_million=1000.0)
    budget.reserve(input_tokens=100, max_output_tokens=100)
    with pytest.raises(BudgetError):
        budget.reserve(input_tokens=1, max_output_tokens=0)
    money = TokenBudget(ceiling=0.1, input_cap=1000, output_cap=1000, price_per_million=1000.0)
    with pytest.raises(BudgetError):
        money.reserve(input_tokens=100, max_output_tokens=100)  # 0.2 > 0.1


def test_require_live_blocks_unimplemented_and_unapproved() -> None:
    with pytest.raises(BudgetError):
        require_live(spec())
    with pytest.raises(BudgetError):
        require_live(spec(live=True, price_per_million=1.0, approved=False))


def test_require_live_allows_local_and_approved() -> None:
    require_live(spec(live=True, price_per_million=0.0))
    require_live(spec(live=True, price_per_million=1.0, approved=True))


def test_retries_transient_then_budget_error() -> None:
    sleeps: list[float] = []

    def flaky(_attempt: int) -> ProviderResult:
        raise TransientFailure("429", retry_after=None)

    with pytest.raises(BudgetError):
        with_retries(flaky, sleep=sleeps.append, reserve=lambda _attempt: None)
    assert sleeps == [5.0, 20.0]


def test_retries_honor_retry_after() -> None:
    sleeps: list[float] = []

    def flaky(_attempt: int) -> ProviderResult:
        raise TransientFailure("429", retry_after=7.5)

    with pytest.raises(BudgetError):
        with_retries(flaky, sleep=sleeps.append, reserve=lambda _attempt: None)
    assert sleeps == [7.5, 7.5]


def test_timeout_is_transient() -> None:
    sleeps: list[float] = []

    def timeout(_attempt: int) -> ProviderResult:
        raise TransientFailure("timeout", retry_after=None)

    with pytest.raises(BudgetError):
        with_retries(timeout, sleep=sleeps.append, reserve=lambda _attempt: None)
    assert sleeps == [5.0, 20.0]


def test_malformed_retries_once_with_doubled_reserve() -> None:
    reserves: list[int] = []
    attempts: list[int] = []

    def call(attempt: int) -> ProviderResult:
        attempts.append(attempt)
        if attempt == 0:
            return ProviderResult(False, "malformed", None, None)
        return ProviderResult(True, "stop", "ok", Usage(input_tokens=1, output_tokens=1))

    result = with_retries(call, sleep=lambda _delay: None, reserve=reserves.append)
    assert result.ok is True
    assert attempts == [0, 1]
    assert reserves == [0, 1]


def test_malformed_failed_when_doubled_reserve_blocked() -> None:
    attempts: list[int] = []

    def call(attempt: int) -> ProviderResult:
        attempts.append(attempt)
        return ProviderResult(False, "malformed", None, None)

    def reserve(attempt: int) -> None:
        if attempt > 0:
            raise BudgetError("no funds for doubled reserve")

    result = with_retries(call, sleep=lambda _delay: None, reserve=reserve)
    assert result.ok is False
    assert result.finish_reason == "failed"
    assert attempts == [0]


def test_malformed_second_failure_returns_failed() -> None:
    attempts: list[int] = []

    def call(attempt: int) -> ProviderResult:
        attempts.append(attempt)
        return ProviderResult(False, "malformed", None, None)

    result = with_retries(call, sleep=lambda _delay: None, reserve=lambda _attempt: None)
    assert result.ok is False
    assert result.finish_reason == "failed"
    assert attempts == [0, 1]


def test_fake_provider_deterministic_and_role_aware() -> None:
    for role, expected_type in (("generator", str), ("judge", dict), ("translator", str)):
        first = FakeProvider(role=role, seed=42)
        second = FakeProvider(role=role, seed=42)
        left = first(0, fingerprint())
        right = second(0, fingerprint())
        assert left.ok and right.ok
        assert left.output == right.output
        assert isinstance(left.output, expected_type)
        assert left.usage is not None
        assert reservation_cost(0.0, left.usage.input_tokens, left.usage.output_tokens) == 0.0
    other_seed = FakeProvider(role="generator", seed=43)(0, fingerprint())
    assert other_seed.output != FakeProvider(role="generator", seed=42)(0, fingerprint()).output


def test_fake_provider_scripted_failures() -> None:
    fake = FakeProvider(role="judge", seed=42, script=("transient", "malformed"))
    with pytest.raises(TransientFailure):
        fake(0, fingerprint())
    result = fake(1, fingerprint())
    assert result.ok is False
    assert result.finish_reason == "malformed"
    result = fake(2, fingerprint())
    assert result.ok is True
    assert fake.calls == [(0, "a" * 64), (1, "a" * 64), (2, "a" * 64)]


def test_fingerprint_digest_stable_and_order_independent() -> None:
    left = fingerprint(parameters=(("temperature", 0.0), ("seed", 42)))
    right = fingerprint(parameters=(("seed", 42), ("temperature", 0.0)))
    assert left.digest() == right.digest()
    changed = fingerprint(parameters=(("temperature", 0.0), ("seed", 43)))
    assert changed.digest() != left.digest()


def test_fake_provider_protocol_system_user_messages() -> None:
    fake = FakeProvider(role="generator", seed=42)
    result = fake(0, fingerprint(), system="System EN", user="user-json")
    assert result.ok
    assert fake.inputs == [(0, "System EN\n\nuser-json")]


def test_fake_provider_system_none_keeps_user_only() -> None:
    fake = FakeProvider(role="generator", seed=42)
    fake(0, fingerprint(), system=None, user="user-json")
    assert fake.inputs == [(0, "user-json")]


def test_fake_provider_counters_and_lengths_key() -> None:
    fake = FakeProvider(role="generator", seed=42)
    assert fake.lengths_key == "chars"
    assert fake.count_chat("System", "user") == len("System") + 2 + len("user")
    assert fake.count_chat(None, "user") == len("user")
    assert fake.count_text("answer") == len("answer")
