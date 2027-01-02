"""H10-D6a milestone 4: live OpenAI-compatible provider adapters.

Офлайн-тесты: фейковый транспорт и фейковый рендерер вместо сети и
transformers; проверки покрывают построение полезной нагрузки по видам
провайдеров, учётные данные только из окружения, классификацию статусов и
повторов, разбор вывода судьи и передачу счётчиков рендерера.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from itersum.evaluation.h10.errors import BudgetError, InvalidInputError
from itersum.evaluation.h10.providers import (
    CallFingerprint,
    ProviderSpec,
    TransientFailure,
    Usage,
)


class FakeTransport:
    """Записывает запросы и возвращает запрограммированные ответы."""

    def __init__(
        self, response: Any = None, status: int = 200, retry_after: float | None = None
    ) -> None:
        self.posts: list[tuple[str, bytes, dict[str, str], float]] = []
        self.response = (
            response
            if response is not None
            else {
                "choices": [{"message": {"content": "answer"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            }
        )
        self.status = status
        self.retry_after = retry_after
        self.exc: BaseException | None = None

    def post(self, url: str, payload: bytes, headers: dict[str, str], timeout: float) -> Any:
        self.posts.append((url, payload, headers, timeout))
        if self.exc is not None:
            raise self.exc
        from itersum.evaluation.h10.live import TransportResponse

        return TransportResponse(self.status, self.response, "req-1", self.retry_after)


class FakeRenderer:
    """Счётчики с фиксированными значениями."""

    def __init__(self, chat: int = 10, text: int = 4) -> None:
        self.chat = chat
        self.text = text

    def count_chat(self, system: str | None, user: str) -> int:
        return self.chat

    def count_text(self, text: str) -> int:
        return self.text


def make_entry(**overrides: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "role": "generator",
        "family": "qwen",
        "id": "Qwen/Qwen3-8B",
        "provider": "cascade_vllm",
        "context_cap": 32768,
        "output_cap": 8192,
        "price": 0.0,
        "revision": "qwen3-8b",
        "tokenizer_revision": "abc123",
    }
    entry.update(overrides)
    return entry


def make_fingerprint(**overrides: Any) -> CallFingerprint:
    defaults: dict[str, Any] = {
        "role": "generator",
        "model": "qwen3-8b",
        "revision": "qwen3-8b",
        "parameters": (("temperature", 0.65), ("top_p", 0.95), ("seed", 42), ("reasoning", "off")),
        "view": None,
        "order": None,
        "limits": (100, 4096),
        "input_sha256": "a" * 64,
    }
    defaults.update(overrides)
    return CallFingerprint(**defaults)


def make_provider(entry: dict[str, Any] | None = None, **kwargs: Any) -> Any:
    from itersum.evaluation.h10.live import build_live_provider

    env = kwargs.pop("env", {"H10_VLLM_BASE_URL": "http://127.0.0.1:8011/v1"})
    transport = kwargs.pop("transport", FakeTransport())
    renderer = kwargs.pop("renderer", FakeRenderer())
    return build_live_provider(
        make_entry() if entry is None else entry,
        env=env,
        transport=transport,
        renderer_factory=lambda: renderer,
        **kwargs,
    )


def ok_body(content: str = "answer", finish: str = "stop", usage: Any = None) -> dict[str, Any]:
    return {
        "choices": [{"message": {"content": content}, "finish_reason": finish}],
        "usage": usage if usage is not None else {"prompt_tokens": 100, "completion_tokens": 20},
    }


def test_build_rejects_unknown_provider_kind() -> None:
    with pytest.raises(InvalidInputError):
        make_provider(make_entry(provider="unknown"))


def test_build_endpoint_defaults_and_env() -> None:
    from itersum.evaluation.h10.live import build_live_provider

    zai = build_live_provider(
        make_entry(provider="zai", id="glm-5.3-flash"),
        env={},
        transport=FakeTransport(),
        renderer_factory=lambda: FakeRenderer(),
    )
    assert zai.endpoint == "https://api.z.ai/api/paas/v4/"
    router = build_live_provider(
        make_entry(provider="routerai", id="thinkingmachines/inkling-2-mini"),
        env={"H10_ROUTERAI_BASE_URL": "https://routerai.ru/api/v1"},
        transport=FakeTransport(),
        renderer_factory=lambda: FakeRenderer(),
    )
    assert router.endpoint == "https://routerai.ru/api/v1"
    with pytest.raises(InvalidInputError):
        build_live_provider(
            make_entry(provider="cascade_vllm"),
            env={},
            transport=FakeTransport(),
            renderer_factory=lambda: FakeRenderer(),
        )


def test_build_endpoint_pinned_url_preferred() -> None:
    """Манифестный base_url переопределяет переменную окружения и умолчания."""
    from itersum.evaluation.h10.live import build_live_provider

    provider = build_live_provider(
        make_entry(provider="cascade_vllm", base_url="http://127.0.0.1:18122/v1"),
        env={"H10_VLLM_BASE_URL": "http://127.0.0.1:9999/v1"},
        transport=FakeTransport(),
        renderer_factory=lambda: FakeRenderer(),
    )
    assert provider.endpoint == "http://127.0.0.1:18122/v1"
    local = build_live_provider(
        make_entry(provider="llama_server", base_url="http://127.0.0.1:8081/v1"),
        env={},
        transport=FakeTransport(),
        renderer_factory=lambda: FakeRenderer(),
    )
    assert local.endpoint == "http://127.0.0.1:8081/v1"


def test_build_api_key_from_env_only() -> None:
    from itersum.evaluation.h10.live import build_live_provider

    zai = build_live_provider(
        make_entry(provider="zai", id="glm-5.3-flash"),
        env={"ZAI_API_KEY": "sk-zai"},
        transport=FakeTransport(),
        renderer_factory=lambda: FakeRenderer(),
    )
    assert zai.api_key == "sk-zai"
    bare = build_live_provider(
        make_entry(provider="llama_server"),
        env={"H10_LLAMA_BASE_URL": "http://127.0.0.1:18213/v1"},
        transport=FakeTransport(),
        renderer_factory=lambda: FakeRenderer(),
    )
    assert bare.api_key is None


def test_build_served_model_prefers_api_version_id() -> None:
    provider = make_provider(make_entry(api_version_id="served-name"))
    assert provider.served_model == "served-name"
    provider = make_provider()
    assert provider.served_model == "Qwen/Qwen3-8B"


def test_build_decoding_whitelist_strict() -> None:
    with pytest.raises(InvalidInputError):
        make_provider(make_entry(decoding={"surprise": 1}))
    provider = make_provider(
        make_entry(
            decoding={
                "thinking": {"type": "enabled"},
                "reasoning_effort": "low",
                "reasoning": {"enabled": False},
                "seed_supported": True,
            }
        )
    )
    assert provider.extra == {
        "thinking": {"type": "enabled"},
        "reasoning_effort": "low",
        "reasoning": {"enabled": False},
    }


def test_payload_temperature_max_tokens_and_parameters() -> None:
    transport = FakeTransport()
    provider = make_provider(transport=transport)
    result = provider(0, make_fingerprint(), system="System EN", user="User question")
    assert result.ok
    url, payload_bytes, headers, timeout = transport.posts[0]
    assert url == "http://127.0.0.1:8011/v1/chat/completions"
    assert timeout == 180.0
    payload = json.loads(payload_bytes.decode("utf-8"))
    assert payload["model"] == "Qwen/Qwen3-8B"
    assert payload["messages"] == [
        {"role": "system", "content": "System EN"},
        {"role": "user", "content": "User question"},
    ]
    assert payload["temperature"] == 0.65
    assert payload["max_tokens"] == 4096
    assert payload["top_p"] == 0.95
    assert "seed" not in payload
    assert "reasoning" not in payload


def test_seed_forwarded_only_when_supported() -> None:
    transport = FakeTransport()
    provider = make_provider(make_entry(decoding={"seed_supported": True}), transport=transport)
    provider(0, make_fingerprint(), system=None, user="question")
    payload = json.loads(transport.posts[0][1].decode("utf-8"))
    assert payload["seed"] == 42


def test_system_message_omitted_when_none() -> None:
    transport = FakeTransport()
    provider = make_provider(transport=transport)
    provider(0, make_fingerprint(), system=None, user="question")
    payload = json.loads(transport.posts[0][1].decode("utf-8"))
    assert payload["messages"] == [{"role": "user", "content": "question"}]


def test_auth_header_only_with_key() -> None:
    transport = FakeTransport()
    provider = make_provider(
        make_entry(provider="zai", id="glm-5.3-flash"),
        env={"ZAI_API_KEY": "sk-secret"},
        transport=transport,
    )
    provider(0, make_fingerprint(), system=None, user="q")
    headers = transport.posts[0][2]
    assert headers.get("Authorization") == "Bearer sk-secret"
    assert "sk-secret" not in json.loads(transport.posts[0][1].decode("utf-8")).values()


def test_transient_status_raises_with_retry_after() -> None:
    transport = FakeTransport(response={}, status=429, retry_after=7.0)
    provider = make_provider(transport=transport)
    with pytest.raises(TransientFailure) as info:
        provider(0, make_fingerprint(), system=None, user="q")
    assert info.value.kind == "429"
    assert info.value.retry_after == 7.0


def test_server_error_status_is_transient() -> None:
    transport = FakeTransport(response={}, status=503)
    provider = make_provider(transport=transport)
    with pytest.raises(TransientFailure) as info:
        provider(0, make_fingerprint(), system=None, user="q")
    assert info.value.kind == "503"
    assert info.value.retry_after is None


def test_non_transient_status_is_budget_error_without_body() -> None:
    transport = FakeTransport(response={"detail": "SECRET-ECHO"}, status=401)
    provider = make_provider(transport=transport)
    with pytest.raises(BudgetError) as info:
        provider(0, make_fingerprint(), system=None, user="q")
    message = str(info.value)
    assert "401" in message
    assert "req-1" in message
    assert "SECRET-ECHO" not in message


def test_transport_transient_failure_propagates() -> None:
    transport = FakeTransport()
    transport.exc = TransientFailure("timeout", retry_after=None)
    provider = make_provider(transport=transport)
    with pytest.raises(TransientFailure) as info:
        provider(0, make_fingerprint(), system=None, user="q")
    assert info.value.kind == "timeout"


def test_stop_returns_output_and_usage() -> None:
    transport = FakeTransport(response=ok_body(content="final answer"))
    provider = make_provider(transport=transport)
    result = provider(0, make_fingerprint(), system=None, user="q")
    assert result.ok
    assert result.finish_reason == "stop"
    assert result.output == "final answer"
    assert result.usage == Usage(100, 20)


def test_missing_usage_returns_none() -> None:
    body = ok_body()
    del body["usage"]
    transport = FakeTransport(response=body)
    provider = make_provider(transport=transport)
    result = provider(0, make_fingerprint(), system=None, user="q")
    assert result.ok
    assert result.usage is None


def test_length_finish_is_truncation() -> None:
    transport = FakeTransport(response=ok_body(content="cut off", finish="length"))
    provider = make_provider(transport=transport)
    result = provider(0, make_fingerprint(), system=None, user="q")
    assert not result.ok
    assert result.finish_reason == "length"


def test_empty_content_not_ok() -> None:
    transport = FakeTransport(response=ok_body(content=""))
    provider = make_provider(transport=transport)
    result = provider(0, make_fingerprint(), system=None, user="q")
    assert not result.ok
    assert result.finish_reason == "empty"


def test_missing_choices_is_malformed() -> None:
    transport = FakeTransport(response={"usage": {"prompt_tokens": 1, "completion_tokens": 1}})
    provider = make_provider(transport=transport)
    result = provider(0, make_fingerprint(), system=None, user="q")
    assert not result.ok
    assert result.finish_reason == "malformed"


def test_non_object_body_is_malformed() -> None:
    transport = FakeTransport(response="plain text")
    provider = make_provider(transport=transport)
    result = provider(0, make_fingerprint(), system=None, user="q")
    assert not result.ok
    assert result.finish_reason == "malformed"


def test_judge_parses_strict_json() -> None:
    transport = FakeTransport(response=ok_body(content='{"score": 7}'))
    provider = make_provider(
        make_entry(role="judge", family="glm", id="glm-5.3-flash"), transport=transport
    )
    result = provider(0, make_fingerprint(role="judge"), system=None, user="review")
    assert result.ok
    assert result.output == {"score": 7}


def test_judge_extracts_json_from_prose() -> None:
    transport = FakeTransport(response=ok_body(content='Sure: {"score": 7, "reason": "ok"}'))
    provider = make_provider(
        make_entry(role="judge", family="glm", id="glm-5.3-flash"), transport=transport
    )
    result = provider(0, make_fingerprint(role="judge"), system=None, user="review")
    assert result.ok
    assert result.output == {"score": 7, "reason": "ok"}


def test_judge_unparseable_output_not_ok() -> None:
    transport = FakeTransport(response=ok_body(content="no json at all"))
    provider = make_provider(
        make_entry(role="judge", family="glm", id="glm-5.3-flash"), transport=transport
    )
    result = provider(0, make_fingerprint(role="judge"), system=None, user="review")
    assert not result.ok
    assert result.finish_reason == "malformed"


def test_generator_output_is_raw_text() -> None:
    transport = FakeTransport(response=ok_body(content="answer text"))
    provider = make_provider(transport=transport)
    result = provider(0, make_fingerprint(), system=None, user="q")
    assert result.output == "answer text"


def test_counts_delegate_to_renderer() -> None:
    provider = make_provider(renderer=FakeRenderer(chat=33, text=7))
    assert provider.count_chat("s", "u") == 33
    assert provider.count_text("text") == 7


def test_spec_carries_manifest_fields() -> None:
    provider = make_provider()
    spec = provider.spec
    assert isinstance(spec, ProviderSpec)
    assert spec.role == "generator"
    assert spec.family == "qwen"
    assert spec.name == "Qwen/Qwen3-8B"
    assert spec.revision == "qwen3-8b"
    assert spec.provider == "cascade_vllm"
    assert spec.context_cap == 32768
    assert spec.output_cap == 8192
    assert spec.live is True
    assert spec.approved is True


def test_fingerprint_digest_includes_template_hash() -> None:
    base = make_fingerprint()
    with_template = make_fingerprint(template_sha256="b" * 64)
    assert base.digest() != with_template.digest()
    assert make_fingerprint(template_sha256=None).digest() == base.digest()


def test_fingerprint_default_template_hash_is_none() -> None:
    assert make_fingerprint().template_sha256 is None


def test_urllib_transport_success(monkeypatch: Any) -> None:
    from itersum.evaluation.h10.live import UrllibTransport

    class FakeResponse:
        status = 200
        headers = {"X-Request-Id": "rid-1"}

        def __enter__(self) -> Any:
            return self

        def __exit__(self, *args: Any) -> Any:
            return None

        def read(self) -> bytes:
            return b'{"ok": true}'

    captured: dict[str, Any] = {}

    def fake_urlopen(request: Any, timeout: float) -> Any:
        captured["request"] = request
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr("itersum.evaluation.h10.live.urllib.request.urlopen", fake_urlopen)
    transport = UrllibTransport()
    response = transport.post("http://x/v1", b"{}", {"Content-Type": "application/json"}, 180.0)
    assert response.status == 200
    assert response.body == {"ok": True}
    assert response.request_id == "rid-1"
    assert captured["timeout"] == 180.0
    assert captured["request"].get_method() == "POST"


def test_urllib_transport_http_error_classified(monkeypatch: Any) -> None:
    from urllib.error import HTTPError

    from itersum.evaluation.h10.live import UrllibTransport

    error = HTTPError(
        "http://x/v1",
        429,
        "rate limited",
        {"Retry-After": "7", "X-Request-Id": "rid-2"},
        None,
    )
    error.read = lambda: b'{"detail": "slow down"}'  # type: ignore[method-assign]
    monkeypatch.setattr(
        "itersum.evaluation.h10.live.urllib.request.urlopen",
        lambda _request, timeout: (_ for _ in ()).throw(error),
    )
    transport = UrllibTransport()
    response = transport.post("http://x/v1", b"{}", {}, 180.0)
    assert response.status == 429
    assert response.request_id == "rid-2"
    assert response.retry_after == 7.0
    assert response.body == {"detail": "slow down"}


def test_urllib_transport_invalid_retry_after_is_none(monkeypatch: Any) -> None:
    from urllib.error import HTTPError

    from itersum.evaluation.h10.live import UrllibTransport

    error = HTTPError("http://x/v1", 503, "boom", {"Retry-After": "soon"}, None)
    error.read = lambda: b""  # type: ignore[method-assign]
    monkeypatch.setattr(
        "itersum.evaluation.h10.live.urllib.request.urlopen",
        lambda _request, timeout: (_ for _ in ()).throw(error),
    )
    transport = UrllibTransport()
    response = transport.post("http://x/v1", b"{}", {}, 180.0)
    assert response.status == 503
    assert response.retry_after is None
    assert response.body is None  # неразбираемое тело → None


def test_urllib_transport_network_error_is_transient(monkeypatch: Any) -> None:
    from urllib.error import URLError

    from itersum.evaluation.h10.live import UrllibTransport

    monkeypatch.setattr(
        "itersum.evaluation.h10.live.urllib.request.urlopen",
        lambda _request, timeout: (_ for _ in ()).throw(URLError("down")),
    )
    transport = UrllibTransport()
    with pytest.raises(TransientFailure) as info:
        transport.post("http://x/v1", b"{}", {}, 180.0)
    assert info.value.kind == "network"


def test_urllib_transport_timeout_is_transient(monkeypatch: Any) -> None:
    from itersum.evaluation.h10.live import UrllibTransport

    monkeypatch.setattr(
        "itersum.evaluation.h10.live.urllib.request.urlopen",
        lambda _request, timeout: (_ for _ in ()).throw(TimeoutError("too slow")),
    )
    transport = UrllibTransport()
    with pytest.raises(TransientFailure) as info:
        transport.post("http://x/v1", b"{}", {}, 180.0)
    assert info.value.kind == "timeout"


def test_build_live_provider_default_renderer_factory(monkeypatch: Any) -> None:
    from itersum.evaluation.h10 import live as live_module
    from itersum.evaluation.h10 import templates as templates_module

    calls: list[Any] = []

    def fake_build_renderer(*args: Any, **kwargs: Any) -> Any:
        calls.append((args, kwargs))
        return FakeRenderer()

    monkeypatch.setattr(templates_module, "build_renderer", fake_build_renderer)
    provider = live_module.build_live_provider(
        make_entry(provider="zai", id="glm-5.3-flash", tokenizer_revision="rev9",
                   chat_template_sha256="a" * 64),
        env={"ZAI_API_KEY": "k"},
        transport=FakeTransport(),
    )
    assert provider.count_chat(None, "q") == 10
    assert calls and calls[0][0][0] == "glm-5.3-flash"
    assert calls[0][1]["template_sha256"] == "a" * 64


def test_build_live_provider_tokenizer_id_preferred(monkeypatch: Any) -> None:
    """Счётный токенизатор может лежать в другом репозитории (GGUF-модели)."""
    from itersum.evaluation.h10 import live as live_module
    from itersum.evaluation.h10 import templates as templates_module

    calls: list[Any] = []

    def fake_build_renderer(*args: Any, **kwargs: Any) -> Any:
        calls.append((args, kwargs))
        return FakeRenderer()

    monkeypatch.setattr(templates_module, "build_renderer", fake_build_renderer)
    live_module.build_live_provider(
        make_entry(provider="llama_server", id="org/model-gguf",
                   tokenizer_id="org/base-model", tokenizer_revision="rev1"),
        env={"H10_LLAMA_BASE_URL": "http://127.0.0.1:8080/v1"},
        transport=FakeTransport(),
    ).count_chat(None, "q")
    assert calls and calls[0][0][0] == "org/base-model"
    assert calls[0][0][1] == "rev1"


def test_build_live_provider_unknown_decoding_rejected() -> None:
    with pytest.raises(InvalidInputError, match="decoding"):
        make_provider(make_entry(decoding={"thinking": {}, "extra": 1}))


def test_renderer_requires_apply_chat_template() -> None:
    from itersum.evaluation.h10.templates import ChatRenderer

    with pytest.raises(InvalidInputError):
        ChatRenderer(object(), template_name="broken")
