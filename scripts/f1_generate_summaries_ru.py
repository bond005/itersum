"""F1-D2: generate RU summary responses over the developer's article corpus.

Mirrors the RU file schema (`{system, query, response}`): streams the article
queries from `~/datasets/cyclic_rlhf/summary.jsonl` (instruction + article),
summarizes with the itersum pipeline and writes a JSONL plus a provenance
sidecar. The RU system prompt is the one recorded in the existing RU file.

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
from pathlib import Path

from itersum.api import summarize_async
from itersum.config import SummarizerConfig

RU_SYSTEM = (
    "Сформулируйте главный тезис текста и кратко перечислите, чем он "
    "подтверждается."
)

WIKI_PATH = Path.home() / "datasets" / "cyclic_rlhf" / "summary.jsonl"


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

    count = 0
    failures = 0
    with out_path.open("w", encoding="utf-8") as handle:
        for query in stream_articles(args.articles, args.seed):
            try:
                result = await summarize_async(query, config)
            except Exception as exc:  # noqa: BLE001 - сбой статьи не должен ронять прогон
                failures += 1
                if failures > 20:
                    print(f"aborting after {failures} consecutive failures: {exc!r}", flush=True)
                    return 2
                continue
            failures = 0
            if not result.text.strip():
                continue
            handle.write(
                json.dumps(
                    {"system": RU_SYSTEM, "query": query, "response": result.text},
                    ensure_ascii=False,
                )
                + "\n"
            )
            count += 1
            if count % 50 == 0:
                print(f"generated {count}/{args.articles}", flush=True)
            if count >= args.articles:
                break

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
    print(f"done: {count} summaries -> {out_path} (sha256 {digest[:16]}…)")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
