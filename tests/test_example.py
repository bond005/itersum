"""B5 test: examples/single_pass.py runs offline against a local fake endpoint."""

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from tests.helpers import chat_body

ROOT = Path(__file__).resolve().parents[1]


def test_example_script_runs_offline() -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802 - stdlib handler name
            length = int(self.headers.get("Content-Length", 0))
            self.rfile.read(length)
            body = json.dumps(chat_body("example summary")).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:
            pass  # silence the request log

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        env = os.environ.copy()
        env["OPENAI_BASE_URL"] = f"http://127.0.0.1:{server.server_address[1]}/v1"
        env["OPENAI_API_KEY"] = "test-key"
        env["OPENAI_MODEL"] = "gpt-4o-mini"
        result = subprocess.run(
            [sys.executable, "examples/single_pass.py"],
            capture_output=True,
            text=True,
            cwd=ROOT,
            env=env,
            timeout=60,
        )
        assert result.returncode == 0, result.stderr
        assert "example summary" in result.stdout
    finally:
        server.shutdown()
