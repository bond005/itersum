"""F1-D2: generate RU summary responses over the developer's article corpus.

Mirrors the RU file schema (`{system, query, response}`): streams the article
queries from `~/datasets/cyclic_rlhf/summary.jsonl` (instruction + article),
summarizes with the itersum pipeline and writes a JSONL plus a provenance
sidecar. The RU system prompt is the one recorded in the existing RU file.

Robustness: concurrent batches, skipped failures, abort after 60 consecutive
failures or 20 minutes without success; restarts resume without duplicates.

Usage:
    python scripts/f1_generate_summaries_ru.py \
        --config data/config_ru_giga31.json --articles 3000 \
        --out data/f1-corpora/ru/summary_responses_ru_giga31.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
import time
from pathlib import Path

from itersum.api import summarize_async
from itersum.config import SummarizerConfig

RU_SYSTEM = (
    "Сформулируйте главный тезис текста и кратко перечислите, чем он "
    "подтверждается."
)

WIKI_PATH = Path.home() / "datasets" / "cyclic_rlhf" / "summary.jsonl"

_BATCH = 32
_STALL_SECONDS = 60 * 60
_CONSECUTIVE_FAILURE_LIMIT = 60
_RESTART_WAIT_SECONDS = 300
_RESTART_ROUNDS_LIMIT = 6


def stream_articles(limit: int, seed: int):
    import random

    rng = random.Random(seed)
    seen = 0
    with WIKI_PATH.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError:
                continue
            query = record.get("query")
            if not isinstance(query, str) or len(query) < 1000:
                continue
            if seen < limit and rng.random() < 0.5:  # детерминированное прореживание
                yield query
            seen += 1
            if seen >= limit * 20:
                break


def load_seen_queries(path: Path) -> set[str]:
    if not path.exists():
        return set()
    seen: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            query = record.get("query")
            if isinstance(query, str):
                seen.add(query)
        except ValueError:
            continue
    return seen


async def generate(
    articles, config: SummarizerConfig, handle, total: int, seen: set[str], initial: int = 0
) -> int:
    count = initial
    consecutive = 0
    restart_rounds = 0
    last_success = time.monotonic()
    pending: list[str] = []

    async def flush(batch: list[str]) -> bool:
        nonlocal count, consecutive, last_success, restart_rounds
        results = await asyncio.gather(
            *[summarize_async(query, config) for query in batch],
            return_exceptions=True,
        )
        for query, result in zip(batch, results, strict=True):
            if isinstance(result, BaseException) or not getattr(result, "text", "").strip():
                consecutive += 1
                if consecutive >= _CONSECUTIVE_FAILURE_LIMIT:
                    restart_rounds += 1
                    if restart_rounds >= _RESTART_ROUNDS_LIMIT:
                        return False
                    print(
                        f"endpoint down ({consecutive} consecutive failures); "
                        f"waiting {_RESTART_WAIT_SECONDS}s (round {restart_rounds})",
                        flush=True,
                    )
                    await asyncio.sleep(_RESTART_WAIT_SECONDS)
                    consecutive = 0
                    continue
                continue
            consecutive = 0
            last_success = time.monotonic()
            handle.write(
                json.dumps(
                    {"system": RU_SYSTEM, "query": query, "response": result.text},
                    ensure_ascii=False,
                )
                + "\n"
            )
            count += 1
            if count % 50 == 0:
                print(f"generated {count}/{total}", flush=True)
        return True

    for query in articles:
        if query in seen:
            continue
        pending.append(query)
        if len(pending) >= _BATCH:
            if not await flush(pending):
                print(f"aborting: {_CONSECUTIVE_FAILURE_LIMIT} consecutive failures", flush=True)
                return count
            pending = []
            if time.monotonic() - last_success > _STALL_SECONDS:
                print("aborting: no success for 20 minutes", flush=True)
                return count
        if count >= total:
            break
    if pending:
        await flush(pending)
    return count


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--articles", type=int, default=3_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    config = SummarizerConfig.from_json(json.loads(Path(args.config).read_text()))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seen = load_seen_queries(out_path)
    existing = sum(
        1 for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()
    ) if out_path.exists() else 0

    with out_path.open("a", encoding="utf-8") as handle:
        try:
            count = await generate(
                stream_articles(args.articles, args.seed), config, handle,
                args.articles, seen, initial=existing,
            )
        except Exception as exc:  # noqa: BLE001 - сбой стрима: финиш с частичным результатом
            print(f"stream failed ({exc!r}); finishing with what was generated", flush=True)
            handle.flush()
            count = sum(
                1
                for line in out_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )

    digest = hashlib.sha256(out_path.read_bytes()).hexdigest()
    meta = {
        "model": config.client.model,
        "endpoint": config.client.base_url,
        "config": config.to_json(),
        "seed": args.seed,
        "articles": count,
        "system_prompt": RU_SYSTEM,
        "source": str(WIKI_PATH),
        "sha256": digest,
    }
    Path(str(out_path) + ".meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"done: {count} summaries -> {out_path} (sha256 {digest[:16]}…)", flush=True)
    # Известный краш финализации (PyGILState_Release) в связке
    # pyarrow/datasets + torch: выходим мимо финализации, всё уже записано.
    import os

    os._exit(0)
    return 0  # unreachable


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
