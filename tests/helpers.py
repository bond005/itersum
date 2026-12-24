"""Shared offline test helpers: fake transports, responses and sleeps."""

import httpx2 as httpx

from itersum.config import ClientConfig


def make_client_cfg(**overrides: object) -> ClientConfig:
    values: dict[str, object] = {
        "model": "gpt-4o-mini",
        "api_key": "test-key",
        "base_url": "http://127.0.0.1:1/v1",
        "rate_min_delay": 0.0,
        "rate_max_per_minute": 10_000,
        "rate_max_simultaneous": 10,
        # Short retry pauses: mutation trials that accidentally hit the real
        # network must fail fast instead of timing out.
        "retry_times_sec": (0.1, 0.1, 0.1, 0.1, 0.1),
    }
    values.update(overrides)
    return ClientConfig(**values)  # type: ignore[arg-type]


def chat_body(
    text: str = "ok", prompt_tokens: int = 10, completion_tokens: int = 20
) -> dict[str, object]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def error_body(message: str, error_type: str, code: str | None = None) -> dict[str, object]:
    return {"error": {"message": message, "type": error_type, "param": None, "code": code}}


def make_transport(handler: object) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))  # type: ignore[arg-type]


class FakeSleep:
    def __init__(self) -> None:
        self.recorded: list[float] = []

    async def __call__(self, delay: float) -> None:
        self.recorded.append(delay)


def messages() -> list[dict[str, str]]:
    return [{"role": "user", "content": "hi"}]
