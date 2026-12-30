"""E1-D7/E9-D4 smoke: the paired runner and the E9 reporter, end to end.

Поднимает локальный поддельный OpenAI-совместимый сервер и гоняет
``scripts/run_paired.py`` (генерация, манифест, resume) и
``scripts/make_e9_reports.py`` (статистика и матрица порогов) без сети и без
моделей. Помечен offline: только loopback.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from tests.helpers import chat_body

pytestmark = pytest.mark.offline

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


class _Handler(BaseHTTPRequestHandler):
    requests: list[str] = []

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length).decode("utf-8")
        type(self).requests.append(body)
        payload = chat_body("RESUMÉ.")
        data = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        pass


@pytest.fixture()
def fake_server() -> object:
    _Handler.requests = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    thread.join(timeout=5)


def write_docs(tmp_path: Path) -> Path:
    short = "короткий документ. " * 20
    long = "слово " * 3000  # 3002 токена — длиннее usable (1918) при окне 2048
    docs = tmp_path / "docs.jsonl"
    docs.write_text(
        "".join(
            json.dumps({"id": "short", "text": short, "reference": "кратко."}, ensure_ascii=False)
            + "\n"
            + json.dumps({"id": "long", "text": long, "reference": "длинно."}, ensure_ascii=False)
            + "\n"
        ),
        encoding="utf-8",
    )
    return docs


def write_config(tmp_path: Path, port: int) -> Path:
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "max_input_tokens": 2048,
                "max_completion_tokens": 64,
                "n_candidates": 1,
                "n_candidates_final": 1,
                "sampling_temperatures": [0.0],
                "language": "en",
                "prompt_lang": "en",
                "client.base_url": f"http://127.0.0.1:{port}/v1",
                "client.model": "gpt-4o-mini",
                "client.rate_min_delay": 0.0,
                "client.rate_max_simultaneous": 8,
                "client.rate_max_per_minute": 10000,
                "client.retry_times_sec": [0.1, 0.1],
                "tokenizer.backend": "tiktoken",
            }
        ),
        encoding="utf-8",
    )
    return config


def run_script(args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
        check=False,
    )


def test_paired_runner_and_e9_reports(tmp_path: Path, fake_server: object) -> None:
    server = fake_server
    port = int(server.server_address[1])  # type: ignore[attr-defined]
    env = dict(os.environ)
    env["OPENAI_API_KEY"] = "test-key"
    env["HF_HUB_OFFLINE"] = "1"
    docs = write_docs(tmp_path)
    config = write_config(tmp_path, port)
    run_dir = tmp_path / "runs" / "en-pilot"

    first = run_script(
        [
            str(SCRIPTS / "run_paired.py"),
            "--input",
            str(docs),
            "--config",
            str(config),
            "--run-id",
            "en-pilot",
            "--kind",
            "pilot",
            "--task",
            "en-smoke",
            "--lang",
            "en",
            "--metrics",
            "rouge-1",
            "--output-dir",
            str(run_dir),
        ],
        env,
    )
    assert first.returncode == 0, first.stderr
    rows = [
        json.loads(line)
        for line in (run_dir / "paired_results.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert len(rows) == 4
    requests_after_first = len(_Handler.requests)
    assert requests_after_first >= 3  # длинный документ прошёл иерархию

    # Манифест запечатан хешами артефактов.
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["artifacts"]["rows"]
    assert manifest["kind"] == "pilot"
    metrics = [
        json.loads(line)
        for line in (run_dir / "metrics.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert {m["id"] for m in metrics} == {"short", "long"}
    assert all("rouge-1" in m["metrics"] for m in metrics)

    # Возобновление: повторный запуск не добавляет запросов.
    second = run_script(
        [
            str(SCRIPTS / "run_paired.py"),
            "--input",
            str(docs),
            "--config",
            str(config),
            "--run-id",
            "en-pilot",
            "--kind",
            "pilot",
            "--task",
            "en-smoke",
            "--lang",
            "en",
            "--metrics",
            "rouge-1",
            "--output-dir",
            str(run_dir),
        ],
        env,
    )
    assert second.returncode == 0, second.stderr
    assert len(_Handler.requests) == requests_after_first

    # Изменение входа запрещает возобновление.
    modified = docs.read_text().replace('"reference": "длинно."', '"reference": "длиннее."')
    docs.write_text(modified, encoding="utf-8")
    third = run_script(
        [
            str(SCRIPTS / "run_paired.py"),
            "--input",
            str(docs),
            "--config",
            str(config),
            "--run-id",
            "en-pilot",
            "--kind",
            "pilot",
            "--task",
            "en-smoke",
            "--lang",
            "en",
            "--metrics",
            "rouge-1",
            "--output-dir",
            str(run_dir),
        ],
        env,
    )
    assert third.returncode != 0
    assert "input changed" in third.stderr

    # Сборка E9: preview для пробного запуска без публикации матрицы.
    report_dir = tmp_path / "reports"
    preview = run_script(
        [
            str(SCRIPTS / "make_e9_reports.py"),
            "--run-dir",
            str(run_dir),
            "--output-dir",
            str(report_dir),
        ],
        env,
    )
    assert preview.returncode == 0, preview.stderr
    assert (report_dir / "preview" / "E9-statistics.md").exists()
    assert (report_dir / "preview" / "E9-statistics_ru.md").exists()
    assert "R > 1" in (report_dir / "preview" / "E9-statistics.md").read_text()
    assert not (report_dir / "thresholds.json").exists()

    # Приёмочный запуск с полным составом ID публикует матрицу.
    run_dir2 = tmp_path / "runs" / "en-accept"
    expected = tmp_path / "expected.txt"
    expected.write_text("short\nlong\n", encoding="utf-8")
    accept = run_script(
        [
            str(SCRIPTS / "run_paired.py"),
            "--input",
            str(docs),
            "--config",
            str(config),
            "--run-id",
            "en-accept",
            "--kind",
            "acceptance",
            "--task",
            "en-smoke",
            "--lang",
            "en",
            "--metrics",
            "rouge-1",
            "--expected-ids",
            str(expected),
            "--output-dir",
            str(run_dir2),
        ],
        env,
    )
    assert accept.returncode == 0, accept.stderr
    publish = run_script(
        [
            str(SCRIPTS / "make_e9_reports.py"),
            "--run-dir",
            str(run_dir2),
            "--output-dir",
            str(report_dir),
            "--publish",
        ],
        env,
    )
    assert publish.returncode == 0, publish.stderr
    assert (report_dir / "thresholds.json").exists()
    assert (report_dir / "E9-statistics.md").exists()
    assert (report_dir / "E9-statistics_ru.md").exists()
    assert (report_dir / "E9-thresholds.md").exists()
    assert (report_dir / "E9-thresholds_ru.md").exists()
    published = json.loads((report_dir / "thresholds.json").read_text())
    assert published["en_bertscore"] is None  # метрики только rouge-1
    assert published["rejected"] is not None
