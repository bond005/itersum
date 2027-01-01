"""H10-D6a: дымовой зонд живых провайдеров (проверка доступа и стоимости).

По одному короткому вызову на провайдера через живые адаптеры (``live.py``);
результаты — только статус, finish_reason, usage и латентность, без текстов
и ключей. Зонд — часть пробной проверки доступа и стоимости D6a §Pilot.1;
полный прогон идёт через ``run --stage ... --live`` с утверждённым манифестом.

Пример:
    python scripts/h10_probe.py zai --model glm-5.3-flash
    python scripts/h10_probe.py routerai --model thinkingmachines/inkling-2-mini
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Sequence

from itersum.evaluation.h10.errors import H10Error
from itersum.evaluation.h10.providers import CallFingerprint

PROBE_USER = "Reply with exactly one word: ready."


def probe(kind: str, model_id: str, max_tokens: int, role: str = "generator") -> dict[str, object]:
    """Один вызов; исключения превращаются в словарь с ошибкой."""
    from itersum.evaluation.h10.live import build_live_provider

    entry = {
        "role": role,
        "family": model_id.split("/")[-1],
        "id": model_id,
        "provider": kind,
        "context_cap": 32768,
        "output_cap": max_tokens,
        "price": 0.0,
        "revision": None,
    }
    if kind == "zai":
        entry["decoding"] = {"thinking": {"type": "enabled"}, "reasoning_effort": "low"}
    provider = build_live_provider(entry, env=os.environ)
    fingerprint = CallFingerprint(
        role=str(entry["role"]),
        model=model_id,
        revision=None,
        parameters=(("temperature", 0),),
        view=None,
        order=None,
        limits=(0, max_tokens),
        input_sha256="0" * 64,
    )
    started = time.monotonic()
    result = provider(0, fingerprint, system=None, user=PROBE_USER)
    elapsed_ms = (time.monotonic() - started) * 1000.0
    return {
        "provider": kind,
        "model": model_id,
        "ok": result.ok,
        "finish_reason": result.finish_reason,
        "usage": (
            {
                "input_tokens": result.usage.input_tokens,
                "output_tokens": result.usage.output_tokens,
            }
            if result.usage is not None
            else None
        ),
        "elapsed_ms": round(elapsed_ms, 1),
        "output_preview": (
            str(result.output)[:40] if result.ok and isinstance(result.output, str) else None
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="h10_probe.py", description="H10 live provider probe")
    parser.add_argument("kind", choices=("zai", "routerai"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-tokens", type=int, default=64)
    args = parser.parse_args(argv)
    try:
        payload = probe(args.kind, args.model, args.max_tokens)
    except H10Error as exc:
        print(json.dumps({"provider": args.kind, "model": args.model, "error": str(exc)},
                         ensure_ascii=False))
        return exc.exit_code
    except Exception as exc:  # pragma: no cover — защитный контур
        print(json.dumps({"provider": args.kind, "model": args.model, "error": repr(exc)},
                         ensure_ascii=False))
        return 4
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    return 0 if payload["ok"] else 3


if __name__ == "__main__":
    sys.exit(main())
