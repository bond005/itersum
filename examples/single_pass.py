"""Single-pass example (B5): summarize a short document through both APIs.

Usage (any OpenAI-compatible endpoint):

    OPENAI_BASE_URL=http://localhost:8000/v1 OPENAI_API_KEY=dummy \
    OPENAI_MODEL=gpt-4o-mini python examples/single_pass.py
"""

from __future__ import annotations

import asyncio
import os
import sys

from itersum import SummarizerConfig, summarize, summarize_async
from itersum.config import ClientConfig

DOCUMENT = (
    "The Mars rover Perseverance landed in Jezero Crater on 18 February 2021. "
    "Its instruments search for signs of ancient microbial life and collect rock "
    "samples for a future return mission. As of 2026 the rover has travelled more "
    "than thirty kilometres and stored over twenty sealed sample tubes."
)


def build_config() -> SummarizerConfig:
    """Configuration from the environment; N=1 disables candidate scoring (B5)."""
    if "OPENAI_MODEL" not in os.environ:
        print(
            "Set OPENAI_BASE_URL, OPENAI_API_KEY and OPENAI_MODEL for your "
            "OpenAI-compatible endpoint.",
            file=sys.stderr,
        )
        raise SystemExit(2)
    return SummarizerConfig(
        max_input_tokens=8192,
        n_candidates=1,
        n_candidates_final=1,
        client=ClientConfig(model=os.environ["OPENAI_MODEL"]),
    )


async def main() -> None:
    config = build_config()
    # The sync API must not run inside the event loop; demonstrate it in a thread.
    sync_result = await asyncio.to_thread(summarize, DOCUMENT, config)
    async_result = await summarize_async(DOCUMENT, config)
    print("sync summary:")
    print(sync_result.text)
    print("\nasync summary:")
    print(async_result.text)
    print(f"\nusage: {sync_result.usage}")
    if sync_result.text != async_result.text:
        print("ERROR: sync and async results differ", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
