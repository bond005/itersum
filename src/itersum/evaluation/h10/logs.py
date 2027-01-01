"""H10-D6a milestone 2: event and attempt logs with flush discipline.

События записываются и сбрасываются на диск при старте этапа, после каждого
элемента, не реже раза в 60 с ожидания (``heartbeat``) и на выходе. Попытки
фиксируют запрос, ключ, номер, причину завершения, токены и стоимость. В
журналах нет текстов, секретов и скрытых рассуждений. Запись атомарная:
полный файл переписывается во временный и заменяется переименованием, поэтому
файл всегда остаётся корректным JSONL; при масштабе пилота (тысячи событий)
стоимость перезаписи приемлема.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from itersum.evaluation.h10.errors import InvalidInputError

EVENT_FORBIDDEN = frozenset({"text", "texts", "secret", "reasoning"})
ATTEMPT_FORBIDDEN = frozenset({"text", "texts", "secret", "reasoning"})
HEARTBEAT_SECONDS = 60.0


def _utc_iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=UTC).isoformat()


class EventLog:
    """Журнал событий этапа: ``events.jsonl`` в корне прогона."""

    def __init__(
        self,
        run_root: Path,
        *,
        run_id: str,
        stage: str,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._path = run_root / "events.jsonl"
        self._run_id = run_id
        self._stage = stage
        self._clock = clock if clock is not None else time.time
        self._last_wait: float | None = None
        self._rows: list[dict[str, Any]] = []
        if self._path.exists():
            for line in self._path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self._rows.append(json.loads(line))

    def event(self, kind: str, **fields: Any) -> None:
        """Записать событие; запрещённые поля (тексты, секреты) отклоняются."""
        forbidden = sorted(set(fields) & EVENT_FORBIDDEN)
        if forbidden:
            raise InvalidInputError(f"forbidden log fields: {', '.join(forbidden)}")
        row: dict[str, Any] = {
            "utc": _utc_iso(self._clock()),
            "run_id": self._run_id,
            "stage": self._stage,
            "kind": kind,
            **fields,
        }
        self._append(row)

    def heartbeat(self, waiting_for: str) -> bool:
        """Событие ожидания не чаще раза в HEARTBEAT_SECONDS; True — записано."""
        now = self._clock()
        if self._last_wait is not None and now - self._last_wait < HEARTBEAT_SECONDS:
            return False
        self._last_wait = now
        self.event("waiting", note=waiting_for)
        return True

    def _append(self, row: Mapping[str, Any]) -> None:
        rows = [*self._rows, dict(row)]
        text = "".join(
            json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in rows
        )
        tmp = self._path.with_suffix(".jsonl.tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, self._path)
        self._rows = rows


class AttemptLog:
    """Журнал попыток провайдеров: ``attempts.jsonl`` в корне прогона."""

    def __init__(
        self,
        run_root: Path,
        *,
        run_id: str,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._path = run_root / "attempts.jsonl"
        self._run_id = run_id
        self._clock = clock if clock is not None else time.time
        self._rows: list[dict[str, Any]] = []
        if self._path.exists():
            for line in self._path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self._rows.append(json.loads(line))

    def attempt(
        self,
        *,
        request_id: str,
        key: str,
        attempt: int,
        finish_reason: str,
        input_tokens: int,
        output_tokens: int,
        cost: float,
        ok: bool,
        **extra: Any,
    ) -> None:
        """Записать попытку; тексты, секреты и рассуждения в журнале запрещены."""
        forbidden = sorted(set(extra) & ATTEMPT_FORBIDDEN)
        if forbidden:
            raise InvalidInputError(f"forbidden log fields: {', '.join(forbidden)}")
        row: dict[str, Any] = {
            "utc": _utc_iso(self._clock()),
            "run_id": self._run_id,
            "request_id": request_id,
            "key": key,
            "attempt": attempt,
            "finish_reason": finish_reason,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost": cost,
            "ok": ok,
            **extra,
        }
        self._append(row)

    def _append(self, row: Mapping[str, Any]) -> None:
        rows = [*self._rows, dict(row)]
        text = "".join(
            json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in rows
        )
        tmp = self._path.with_suffix(".jsonl.tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, self._path)
        self._rows = rows
