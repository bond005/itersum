"""F1-D2: generate EN summary responses over streamed Wikipedia articles.

Mirrors the RU summary file schema (`{system, query, response}`): streams the
pinned `20231101.en` revision of wikimedia/wikipedia, summarizes each article
with the itersum pipeline and writes a JSONL plus a provenance sidecar.

Robustness: articles are generated in concurrent batches (the shared client
caps simultaneity); a failed article is skipped; the run aborts after 60
consecutive failures or after 20 minutes without a single success. On
restart the script resumes without duplicates (it skips articles whose
queries are already in the output file).

Usage:
    python scripts/f1_generate_summaries_en.py \
        --config data/config_en_qwen.json --articles 3000 \
        --out data/f1-corpora/en/summary_responses_en_qwen.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
import sys
import time
from dataclasses import replace
from pathlib import Path

from itersum.api import summarize_async
from itersum.config import SummarizerConfig

_TEMP_BUCKET_STEP = 0.05  # сетка бакетов: движок кэшируется по конфигу (api._engine)


def draw_temperature(query: str, run_seed: int, lo: float, hi: float) -> float:
    """Temperature ~ U[lo; hi] rounded to the 0.05 bucket grid.

    Deterministic in (run_seed, query): a restart reproduces the same cache
    key (the client cache is keyed by temperature as well). Rounding gives a
    finite set of buckets — one cached engine per bucket instead of one per
    request (the engine is cached per full config in api._engine).
    """
    raw = random.Random(f"{run_seed}:{query}").uniform(lo, hi)
    buckets = round((hi - lo) / _TEMP_BUCKET_STEP)
    steps = round((raw - lo) / _TEMP_BUCKET_STEP)
    return round(lo + min(steps, buckets) * _TEMP_BUCKET_STEP, 2)

EN_SYSTEM = (
    "State the main thesis of the text and briefly list what supports it."
)

_BATCH = 32
_STALL_SECONDS = 60 * 60
_CONSECUTIVE_FAILURE_LIMIT = 60
_RESTART_WAIT_SECONDS = 300
_RESTART_ROUNDS_LIMIT = 6


def stream_articles(limit: int, seed: int):
    import random

    from datasets import load_dataset  # type: ignore[import-not-found]

    stream = load_dataset(
        "wikimedia/wikipedia", "20231101.en", split="train", streaming=True
    )
    rng = random.Random(seed)
    seen = 0
    for article in stream:
        title = str(article.get("title") or "")
        text = str(article.get("text") or "")
        if not title or len(text) < 2000:
            continue
        if seen < limit and rng.random() < 0.5:  # детерминированное прореживание
            yield title, text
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
    articles,
    config: SummarizerConfig,
    handle,
    total: int,
    seen: set[str],
    initial: int = 0,
    temp_range: tuple[float, float] | None = None,
    run_seed: int = 42,
) -> int:
    count = initial
    consecutive = 0
    restart_rounds = 0
    last_success = time.monotonic()
    pending: list[tuple[str, str, float | None, SummarizerConfig]] = []

    async def flush(batch: list[tuple[str, str, float | None, SummarizerConfig]]) -> bool:
        nonlocal count, consecutive, last_success, restart_rounds
        queries = [f"{title}\n\n{text}" for title, text, _, _ in batch]
        results = await asyncio.gather(
            *(
                summarize_async(query, call_cfg)
                for query, (_, _, _, call_cfg) in zip(queries, batch, strict=True)
            ),
            return_exceptions=True,
        )
        for (_title, _text, temperature, _), query, result in zip(
            batch, queries, results, strict=True
        ):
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
            record: dict[str, object] = {
                "system": EN_SYSTEM,
                "query": query,
                "response": result.text,
                "max_completion_tokens": config.max_completion_tokens,
            }
            if temperature is not None:
                record["temperature"] = temperature
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
            if count % 100 == 0:
                print(f"generated {count}/{total}", flush=True)
        return True

    for title, text in articles:
        query = f"{title}\n\n{text}"
        if query in seen:
            continue
        temperature: float | None = None
        call_cfg = config
        if temp_range is not None:
            temperature = draw_temperature(query, run_seed, temp_range[0], temp_range[1])
            call_cfg = replace(config, sampling_temperatures=(temperature,))
        pending.append((title, text, temperature, call_cfg))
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
    parser.add_argument(
        "--temp-lo",
        type=float,
        default=None,
        help="lower bound of the uniform per-request temperature (with --temp-h)",
    )
    parser.add_argument(
        "--temp-h",
        type=float,
        default=None,
        help="upper bound of the uniform per-request temperature (with --temp-lo)",
    )
    args = parser.parse_args()

    if (args.temp_lo is None) != (args.temp_h is None):
        parser.error("--temp-lo and --temp-h must be given together")
    if args.temp_lo is not None and not (0.0 < args.temp_lo <= args.temp_h):
        parser.error("--temp-lo must satisfy 0 < lo <= hi")
    temp_range = (
        None if args.temp_lo is None else (args.temp_lo, args.temp_h)
    )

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
                temp_range=temp_range, run_seed=args.seed,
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
        "system_prompt": EN_SYSTEM,
        "source_revision": "20231101.en",
        "sha256": digest,
    }
    if temp_range is not None:
        meta["temp_range"] = [temp_range[0], temp_range[1]]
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
