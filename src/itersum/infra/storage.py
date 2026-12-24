"""Disk response cache and cost tracking helpers (B4, spec v1.4 §7.1, §8).

The cache is keyed by the SHA-256 of the canonical request JSON (model,
messages, temperature, max_tokens). Writes are atomic (temp file + replace).
Corrupt entries and IO failures degrade to a miss / uncached run with a
warning recorded on the cache object; they never crash a run. Keys derive
from request content only: no headers, no credentials, ever.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path

from itersum.infra.client import CacheRequest, Completion


def make_cache_key(request: CacheRequest) -> str:
    """SHA-256 hex of the canonical request JSON (B4)."""
    payload = json.dumps(asdict(request), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _read_entry(path: Path) -> Completion | None:
    """Read one cache entry; None for missing, corrupt or schema-violating files."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    text = data.get("text")
    prompt_tokens = data.get("prompt_tokens")
    completion_tokens = data.get("completion_tokens")
    if not isinstance(text, str):
        return None
    if isinstance(prompt_tokens, bool) or not isinstance(prompt_tokens, int) or prompt_tokens < 0:
        return None
    if (
        isinstance(completion_tokens, bool)
        or not isinstance(completion_tokens, int)
        or completion_tokens < 0
    ):
        return None
    return Completion(
        text=text,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        from_cache=True,
    )


def _write_entry(path: Path, completion: Completion) -> None:
    payload = {
        "text": completion.text,
        "prompt_tokens": completion.prompt_tokens,
        "completion_tokens": completion.completion_tokens,
    }
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".itersum-cache-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


class DiskResponseCache:
    """Async disk cache for completions; the B4 implementation of the B3 protocol."""

    def __init__(self, cache_dir: str | Path) -> None:
        self._dir = Path(cache_dir)
        self.warnings: list[str] = []

    def _path(self, key: str) -> Path:
        return self._dir / f"{key}.json"

    async def get(self, request: CacheRequest) -> Completion | None:
        path = self._path(make_cache_key(request))
        if not path.exists():
            return None
        try:
            entry = await asyncio.to_thread(_read_entry, path)
        except OSError as exc:
            self.warnings.append(f"cache: cannot read {path.name}: {exc}")
            return None
        if entry is None:
            self.warnings.append(f"cache: corrupt entry {path.name}; treated as a miss")
        return entry

    async def put(self, request: CacheRequest, completion: Completion) -> None:
        path = self._path(make_cache_key(request))
        try:
            self._dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            self.warnings.append(f"cache: cannot create {self._dir}: {exc}")
            return
        try:
            await asyncio.to_thread(_write_entry, path, completion)
        except OSError as exc:
            self.warnings.append(f"cache: cannot write {path.name}: {exc}")


def build_cache(cache_dir: str | None) -> DiskResponseCache | None:
    """Construct the disk cache for a cache_dir; None disables caching (B4)."""
    return DiskResponseCache(cache_dir) if cache_dir else None
