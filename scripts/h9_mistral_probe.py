#!/usr/bin/env python3
"""H9-D1b: probe the served Mistral-Small-4 judge before holdout labelling.

Checks the endpoint, the served model identity, and labels one pilot pair with
the same Ragas prompts to verify compatibility (revision, chat template,
reasoning mode, parsing). Run after the vLLM service and the SSH tunnel are up:

    python scripts/h9_mistral_probe.py --endpoint http://127.0.0.1:18212/v1 \
        --pairs data/h9-pilot/pairs.jsonl --pair 0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from itersum.evaluation.h9_judge import (
    H9_MISTRAL_MODEL,
    JudgeSettings,
    load_ragas_prompts,
    make_labeler,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", default="http://127.0.0.1:18212/v1")
    parser.add_argument("--pairs", default="data/h9-pilot/pairs.jsonl")
    parser.add_argument("--pair", type=int, default=0)
    parser.add_argument("--workdir", default="reports/h9-mistral")
    args = parser.parse_args()

    pairs = [
        json.loads(line)
        for line in Path(args.pairs).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    row = pairs[args.pair]

    settings = JudgeSettings(
        endpoint=args.endpoint,
        api_key="EMPTY",  # vLLM не требует ключа; OpenAI-клиент — да
        model=H9_MISTRAL_MODEL,
        reasoning_effort="none",  # шаблон Mistral: 'none' | 'high'
        thinking=False,
        prompts_hash=load_ragas_prompts("low", "low", "en")[5],
    )
    labeler = make_labeler(
        settings, cache_dir=Path(args.workdir) / "cache", judge_name="mistral"
    )
    print(
        f"probing {row['doc_id']}/{row['cand_id']} "
        f"({row['lang']}, doc {len(row['document'])} chars)",
        flush=True,
    )
    label = labeler.label(
        row["doc_id"], row["document"], row["cand_id"], row["candidate"]
    )
    print(json.dumps(label.to_dict(), ensure_ascii=False, indent=2), flush=True)
    attempts = labeler.client.attempts
    usage: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0}
    for attempt in attempts:
        usage["prompt_tokens"] += attempt.prompt_tokens or 0
        usage["completion_tokens"] += attempt.completion_tokens or 0
    print(f"attempts={len(attempts)} usage={usage}", flush=True)


if __name__ == "__main__":
    main()
