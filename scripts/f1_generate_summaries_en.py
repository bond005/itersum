"""F1-D2: generate EN summary responses over streamed Wikipedia articles.

Mirrors the RU summary file schema (`{system, query, response}`): streams the
pinned `20231101.en` revision of wikimedia/wikipedia, summarizes each article
with the itersum pipeline (single fold for articles under the payload limit)
and writes a JSONL plus a provenance sidecar. Runs against the qwen endpoint;
other EN models can append their own files later with the same schema.

Usage:
    python scripts/f1_generate_summaries_en.py \
        --config data/config_en_qwen.json --articles 20000 \
        --out data/f1-corpora/en/summary_responses_en_qwen.jsonl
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

EN_SYSTEM = (
    "State the main thesis of the text and briefly list what supports it."
)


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


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--articles", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    config = SummarizerConfig.from_json(json.loads(Path(args.config).read_text()))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    failures = 0
    with out_path.open("w", encoding="utf-8") as handle:
        for title, text in stream_articles(args.articles, args.seed):
            try:
                result = await summarize_async(text, config)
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
                    {"system": EN_SYSTEM, "query": f"{title}\n\n{text}", "response": result.text},
                    ensure_ascii=False,
                )
                + "\n"
            )
            count += 1
            if count % 100 == 0:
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
        "system_prompt": EN_SYSTEM,
        "source_revision": "20231101.en",
        "sha256": digest,
    }
    Path(str(out_path) + ".meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"done: {count} summaries -> {out_path} (sha256 {digest[:16]}…)")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
