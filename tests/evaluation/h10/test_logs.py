"""H10-D6a milestone 2: event and attempt logs with flush discipline."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from itersum.evaluation.h10.errors import InvalidInputError
from itersum.evaluation.h10.logs import AttemptLog, EventLog


def read_lines(path: Path) -> list[dict[str, object]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


class FakeClock:
    def __init__(self, start: float = 1_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


def test_event_flushed_on_write(tmp_path: Path) -> None:
    log = EventLog(tmp_path, run_id="r1", stage="sources", clock=FakeClock())
    log.event("start")
    rows = read_lines(tmp_path / "events.jsonl")
    assert len(rows) == 1
    row = rows[0]
    assert row["kind"] == "start"
    assert row["run_id"] == "r1"
    assert row["stage"] == "sources"
    assert isinstance(row["utc"], str) and row["utc"]


def test_heartbeat_gate(tmp_path: Path) -> None:
    clock = FakeClock()
    log = EventLog(tmp_path, run_id="r1", stage="generate", clock=clock)
    assert log.heartbeat("waiting for item 1") is True
    clock.now += 59.0
    assert log.heartbeat("still waiting") is False
    clock.now += 1.0
    assert log.heartbeat("still waiting") is True
    rows = read_lines(tmp_path / "events.jsonl")
    assert [row["kind"] for row in rows] == ["waiting", "waiting"]
    assert rows[0]["note"] == "waiting for item 1"


def test_event_rejects_forbidden_fields(tmp_path: Path) -> None:
    log = EventLog(tmp_path, run_id="r1", stage="sources", clock=FakeClock())
    for field in ("text", "texts", "secret", "reasoning"):
        with pytest.raises(InvalidInputError):
            log.event("item", **{field: "content"})


def test_attempt_rejects_forbidden_fields(tmp_path: Path) -> None:
    log = AttemptLog(tmp_path, run_id="r1", clock=FakeClock())
    with pytest.raises(InvalidInputError):
        log.attempt(
            request_id="req1",
            key="k1",
            attempt=0,
            finish_reason="stop",
            input_tokens=1,
            output_tokens=1,
            cost=0.0,
            ok=True,
            text="leak",
        )


def test_atomic_write_no_tmp_leftover(tmp_path: Path) -> None:
    log = EventLog(tmp_path, run_id="r1", stage="sources", clock=FakeClock())
    for index in range(5):
        log.event("item", index=index)
    assert list(tmp_path.glob("*.tmp")) == []
    assert len(read_lines(tmp_path / "events.jsonl")) == 5


def test_attempt_fields(tmp_path: Path) -> None:
    log = AttemptLog(tmp_path, run_id="r1", clock=FakeClock())
    log.attempt(
        request_id="req1",
        key="k1",
        attempt=0,
        finish_reason="stop",
        input_tokens=10,
        output_tokens=5,
        cost=0.0,
        ok=True,
    )
    rows = read_lines(tmp_path / "attempts.jsonl")
    assert len(rows) == 1
    row = rows[0]
    assert row["request_id"] == "req1"
    assert row["key"] == "k1"
    assert row["attempt"] == 0
    assert row["finish_reason"] == "stop"
    assert row["input_tokens"] == 10
    assert row["output_tokens"] == 5
    assert row["cost"] == 0.0
    assert row["ok"] is True
    assert row["run_id"] == "r1"


def test_existing_rows_preserved(tmp_path: Path) -> None:
    (tmp_path / "events.jsonl").write_text(
        '{"utc":"2027-01-01T00:00:00+00:00","run_id":"r1","stage":"sources","kind":"start"}\n',
        encoding="utf-8",
    )
    log = EventLog(tmp_path, run_id="r1", stage="sources", clock=FakeClock())
    log.event("item")
    rows = read_lines(tmp_path / "events.jsonl")
    assert len(rows) == 2
    assert rows[0]["kind"] == "start"
    assert rows[1]["kind"] == "item"
