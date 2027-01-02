"""H10-D6a milestone 4: live OpenAI-compatible provider adapters.

Четыре вида провайдеров (Z.AI, vLLM на «Каскаде», RouterAI, локальный
llama-server) говорят на OpenAI Chat Completions; один класс параметризуется
записью ``models[]`` манифеста. Учётные данные читаются только из окружения
в момент сборки и не попадают ни в журналы, ни в полезную нагрузку.
Транспорт инъектируемый (по умолчанию urllib, тайм-аут 180 с). 429/5xx и
тайм-аут/сеть поднимают ``TransientFailure`` (политика повторов D6a на этапе),
нетранзиентные HTTP-ошибки — ``BudgetError`` без тела ответа. Вывод судьи
разбирается строго как JSON (с запасным извлечением фигурных скобок).
Подсчёт до отправки — счётчики рендерера (I1).

RouterAI: base ``https://routerai.ru/api/v1``, провайдер закрепляется полями
``decoding`` манифеста (белый список ниже); коммерческие детали предоставляет
руководитель (H10-execution D6a §Pilot.1).
"""

from __future__ import annotations

import json
import os
import socket
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from itersum.evaluation.h10.errors import BudgetError, InvalidInputError
from itersum.evaluation.h10.providers import (
    CallFingerprint,
    ProviderResult,
    ProviderSpec,
    TransientFailure,
    Usage,
)

LIVE_PROVIDER_KINDS = ("zai", "cascade_vllm", "routerai", "llama_server")
FORWARD_KEYS = frozenset(
    {
        "provider",
        "quantization",
        "thinking",
        "reasoning",
        "reasoning_effort",
        "chat_template_kwargs",
        "response_format",
    }
)
DECODING_KEYS = FORWARD_KEYS | {"seed_supported"}
DEFAULT_BASE_URLS = {
    "zai": "https://api.z.ai/api/paas/v4/",
    "routerai": "https://routerai.ru/api/v1",
}
BASE_ENV = {
    "cascade_vllm": "H10_VLLM_BASE_URL",
    "routerai": "H10_ROUTERAI_BASE_URL",
    "llama_server": "H10_LLAMA_BASE_URL",
}
AUTH_ENV = {
    "zai": "ZAI_API_KEY",
    "routerai": "ROUTERAI_API_KEY",
    "cascade_vllm": "H10_VLLM_API_KEY",
    "llama_server": None,
}
DEFAULT_TIMEOUT = 180.0


@dataclass(frozen=True)
class TransportResponse:
    """Ответ транспорта: статус, тело (JSON или произвольное), ID запроса."""

    status: int
    body: Any
    request_id: str | None = None
    retry_after: float | None = None


class Transport(Protocol):
    """Протокол HTTP-транспорта; тесты подставляют фейк вместо urllib."""

    def post(
        self, url: str, payload: bytes, headers: Mapping[str, str], timeout: float
    ) -> TransportResponse: ...


class UrllibTransport:
    """Стандартный транспорт на urllib; сетевые ошибки — TransientFailure."""

    def __init__(self, timeout: float = DEFAULT_TIMEOUT) -> None:
        self.timeout = timeout

    def post(
        self, url: str, payload: bytes, headers: Mapping[str, str], timeout: float
    ) -> TransportResponse:
        request = urllib.request.Request(url, data=payload, headers=dict(headers), method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = response.read()
                status = int(response.status)
        except urllib.error.HTTPError as exc:
            status = int(exc.code)
            body = exc.read() if hasattr(exc, "read") else b""
            return self._classified(
                status, _decode_body(body), exc.headers.get("X-Request-Id"), exc.headers
            )
        except (urllib.error.URLError, TimeoutError) as exc:
            raise TransientFailure(
                "timeout" if isinstance(exc, (socket.timeout, TimeoutError)) else "network"
            ) from exc
        return TransportResponse(
            status, _decode_body(body), response.headers.get("X-Request-Id"), None
        )

    @staticmethod
    def _classified(
        status: int, body: Any, request_id: str | None, headers: Any
    ) -> TransportResponse:
        retry_after = _parse_retry_after(headers.get("Retry-After"))
        return TransportResponse(status, body, request_id, retry_after)


def _decode_body(body: bytes) -> Any:
    try:
        return json.loads(body.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None


def _parse_retry_after(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        parsed = float(value)
    except ValueError:
        return None
    return parsed if parsed >= 0 else None


class LiveProvider:
    """OpenAI-совместимый адаптер по поправленному протоколу провайдера.

    ``max_tokens`` берётся из ``fingerprint.limits[1]`` (этап передаёт резерв
    с удвоением на повторной попытке). Параметры отпечатка попадают в запрос,
    кроме ``seed`` (только при ``decoding.seed_supported``) и ``reasoning``
    (поведение задаёт манифест через ``decoding``).
    """

    def __init__(
        self,
        *,
        spec: ProviderSpec,
        endpoint: str,
        served_model: str,
        api_key: str | None,
        renderer_factory: Callable[[], Any],
        extra: Mapping[str, Any],
        seed_supported: bool = False,
        transport: Transport | None = None,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        self.spec = spec
        self.endpoint = endpoint
        self.served_model = served_model
        self.api_key = api_key
        self._renderer_factory = renderer_factory
        self.extra = dict(extra)
        self.seed_supported = seed_supported
        self._transport = transport if transport is not None else UrllibTransport(timeout)
        self._timeout = timeout
        self._renderer: Any | None = None

    def _renderer_obj(self) -> Any:
        if self._renderer is None:
            self._renderer = self._renderer_factory()
        return self._renderer

    def count_chat(self, system: str | None, user: str) -> int:
        """Токены полного отрисованного чата (проверка I1 до отправки)."""
        return int(self._renderer_obj().count_chat(system, user))

    def count_text(self, text: str) -> int:
        """Токены текста с обрамлением (ключи ``texts.lengths``)."""
        return int(self._renderer_obj().count_text(text))

    @property
    def lengths_key(self) -> str:
        """Ключ ``texts.lengths`` для живых провайдеров — ID модели."""
        return self.spec.name

    def __call__(
        self,
        attempt: int,
        fingerprint: CallFingerprint,
        *,
        system: str | None = None,
        user: str = "",
    ) -> ProviderResult:
        del attempt  # политика повторов целиком на этапе (with_retries)
        messages: list[dict[str, str]] = []
        if system is not None:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})
        parameters = dict(fingerprint.parameters)
        payload: dict[str, Any] = {
            "model": self.served_model,
            "messages": messages,
            "temperature": parameters.get("temperature", 0.0),
            "max_tokens": int(fingerprint.limits[1]),
        }
        for key, value in parameters.items():
            if key in ("temperature", "seed", "reasoning"):
                continue
            payload[key] = value
        if "seed" in parameters and self.seed_supported:
            payload["seed"] = parameters["seed"]
        for key in FORWARD_KEYS:
            if key in self.extra:
                payload[key] = self.extra[key]
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key is not None:
            headers["Authorization"] = f"Bearer {self.api_key}"
        response = self._transport.post(
            self.endpoint.rstrip("/") + "/chat/completions",
            json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers,
            self._timeout,
        )
        if response.status in (429,) or 500 <= response.status < 600:
            raise TransientFailure(str(response.status), retry_after=response.retry_after)
        if response.status != 200:
            raise BudgetError(f"provider http {response.status} (request {response.request_id})")
        body = response.body
        if (
            not isinstance(body, dict)
            or not isinstance(body.get("choices"), list)
            or not body["choices"]
        ):
            return ProviderResult(False, "malformed", None, None)
        choice = body["choices"][0]
        if not isinstance(choice, dict):
            return ProviderResult(False, "malformed", None, None)
        content = (
            (choice.get("message") or {}).get("content")
            if isinstance(choice.get("message"), dict)
            else None
        )
        finish = choice.get("finish_reason")
        usage = _extract_usage(body.get("usage"))
        if not isinstance(content, str) or not content:
            return ProviderResult(False, "empty", None, usage)
        if finish == "stop":
            output = _parse_output(self.spec.role, content)
            if output is None:
                return ProviderResult(False, "malformed", None, usage)
            return ProviderResult(True, "stop", output, usage)
        return ProviderResult(False, str(finish or "unknown"), None, usage)


def _extract_usage(usage: Any) -> Usage | None:
    if not isinstance(usage, dict):
        return None
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    if (
        isinstance(prompt, int)
        and not isinstance(prompt, bool)
        and isinstance(completion, int)
        and not isinstance(completion, bool)
    ):
        return Usage(prompt, completion)
    return None


def _parse_output(role: str, content: str) -> Any:
    if role != "judge":
        return content
    try:
        parsed = json.loads(content)
    except ValueError:
        start = content.find("{")
        end = content.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            parsed = json.loads(content[start : end + 1])
        except ValueError:
            return None
    return parsed if isinstance(parsed, dict) else None


def build_live_provider(
    entry: Mapping[str, Any],
    *,
    env: Mapping[str, str] | None = None,
    transport: Transport | None = None,
    renderer_factory: Callable[[], Any] | None = None,
    template_path: Any = None,
) -> LiveProvider:
    """Собрать живой адаптер из записи ``models[]`` манифеста.

    ``env`` — словарь окружения (run.py передаёт ``os.environ``); в тестах —
    фиксированный словарь. ``renderer_factory`` по умолчанию строит
    ``ChatRenderer`` из ``tokenizer_revision``/``chat_template_sha256``.
    """
    environment = dict(os.environ) if env is None else dict(env)
    kind = entry.get("provider")
    if kind not in LIVE_PROVIDER_KINDS:
        raise InvalidInputError(
            f"unknown live provider kind {kind!r}; expected one of {', '.join(LIVE_PROVIDER_KINDS)}"
        )
    pinned_url = entry.get("base_url")
    endpoint = (
        pinned_url
        if isinstance(pinned_url, str) and pinned_url
        else DEFAULT_BASE_URLS.get(str(kind)) or environment.get(str(BASE_ENV[kind]))
    )
    if not isinstance(endpoint, str) or not endpoint:
        raise InvalidInputError(f"no base URL for provider kind {kind!r}: set {BASE_ENV[kind]}")
    auth_var = AUTH_ENV[kind]
    api_key = environment.get(auth_var) if auth_var is not None else None
    decoding = entry.get("decoding") or {}
    if not isinstance(decoding, dict):
        raise InvalidInputError(f"models[] decoding must be an object, got {decoding!r}")
    unknown = sorted(set(decoding) - DECODING_KEYS)
    if unknown:
        raise InvalidInputError(
            f"models[] decoding: unknown keys {unknown} (allowed: {sorted(DECODING_KEYS)})"
        )
    extra = {key: decoding[key] for key in FORWARD_KEYS if key in decoding}
    if renderer_factory is None:
        from itersum.evaluation.h10.templates import build_renderer

        tokenizer_model = entry.get("tokenizer_id") or str(entry["id"])
        revision = entry.get("tokenizer_revision")

        def default_factory() -> Any:
            return build_renderer(
                tokenizer_model,
                revision if isinstance(revision, str) else None,
                template_path=template_path,
                template_sha256=(
                    entry.get("chat_template_sha256")
                    if isinstance(entry.get("chat_template_sha256"), str)
                    else None
                ),
            )

        renderer_factory = default_factory
    spec = ProviderSpec(
        role=str(entry["role"]),
        family=str(entry["family"]),
        name=str(entry["id"]),
        revision=entry.get("revision") if isinstance(entry.get("revision"), str) else None,
        provider=str(kind),
        context_cap=int(entry["context_cap"]),
        output_cap=int(entry["output_cap"]),
        price_per_million=float(entry.get("price", 0.0)),
        live=True,
        approved=True,
    )
    served_model = entry.get("api_version_id")
    if not isinstance(served_model, str) or not served_model:
        served_model = str(entry["id"])
    return LiveProvider(
        spec=spec,
        endpoint=endpoint,
        served_model=served_model,
        api_key=api_key,
        renderer_factory=renderer_factory,
        extra=extra,
        seed_supported=decoding.get("seed_supported") is True,
        transport=transport,
    )
