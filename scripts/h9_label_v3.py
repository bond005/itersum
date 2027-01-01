#!/usr/bin/env python3
"""H9-D8 (v3): разметка пар Simple Criteria Scoring через Mistral-Small-4.

Один вызов судьи на пару; метка Q = score/10. Mistral-Small-4 на vLLM
«Каскада» (порт 18212 через туннель). Кэш и учёт попыток как в H9-D1a.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from itersum.evaluation.h9_judge import JudgeSettings
from itersum.evaluation.h9_judge_v3 import (
    QLabelCache,
    SimpleCriteriaLabeler,
    criteria_identity,
)


def load_pairs(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--judge", default="mistral")
    parser.add_argument("--endpoint", default="http://127.0.0.1:18212/v1")
    parser.add_argument("--model", default="mistral-small-4")
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    pairs = load_pairs(Path(args.pairs))
    if args.workers > 1:
        import hashlib

        def doc_bucket(doc_id: str) -> int:
            digest = hashlib.sha256(str(doc_id).encode("utf-8")).digest()
            return int(digest[0]) % int(args.workers)

        pairs = [
            row
            for row in pairs
            if doc_bucket(row["doc_id"]) == args.worker_index
        ]
    if args.limit:
        pairs = pairs[: args.limit]
    if not pairs:
        raise SystemExit("no pairs to label")

    settings = JudgeSettings(
        endpoint=args.endpoint,
        api_key="EMPTY",
        model=args.model,
        max_tokens=args.max_tokens,
        reasoning_effort="none",
        thinking=False,
        prompts_hash=criteria_identity(),
        max_attempts=args.max_attempts,
    )

    from ragas.metrics import SimpleCriteriaScore

    from itersum.evaluation import h9_judge_v3 as v3

    metric = SimpleCriteriaScore(name="q", definition=v3.CRITERIA_DEFINITION)
    prompt = metric.single_turn_prompt

    from itersum.evaluation.h9_judge import ChatClient

    client = ChatClient(settings)
    workdir = Path(args.workdir)
    labeler = SimpleCriteriaLabeler(
        settings,
        client,
        prompt,
        QLabelCache(workdir / "cache", args.judge),
    )

    worker_tag = "" if args.workers == 1 else f"-w{args.worker_index}"
    results_path = workdir / f"labels-{args.judge}{worker_tag}.jsonl"
    accounting_path = workdir / f"accounting-{args.judge}{worker_tag}.jsonl"
    workdir.mkdir(parents=True, exist_ok=True)

    written_keys: set[tuple[str, str]] = set()
    if results_path.exists():
        for line in results_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                existing = json.loads(line)
                written_keys.add((str(existing["doc_id"]), str(existing["cand_id"])))
            except (KeyError, ValueError):
                continue

    results_handle = results_path.open("a", encoding="utf-8")
    accounting_handle = accounting_path.open("a", encoding="utf-8")

    cached = missing = errors = 0
    start = time.monotonic()
    for index, row in enumerate(pairs, start=1):
        before = len(client.attempts)
        try:
            label = labeler.label(
                row["doc_id"],
                row["cand_id"],
                row.get("split", ""),
                row.get("domain", ""),
                row["candidate"],
                row["reference"],
            )
            if before == len(client.attempts):
                cached += 1
            if label.status != "ok":
                missing += 1
        except Exception as error:  # noqa: BLE001
            errors += 1
            record = {
                "doc_id": row["doc_id"],
                "cand_id": row["cand_id"],
                "status": "error",
                "error": str(error)[:300],
            }
            key = (str(row["doc_id"]), str(row["cand_id"]))
            if key not in written_keys:
                results_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                results_handle.flush()
            print(
                f"[{index}/{len(pairs)}] error {row['doc_id']}/{row['cand_id']}: "
                f"{str(error)[:120]}",
                flush=True,
            )
            continue
        record = {
            "doc_id": row["doc_id"],
            "cand_id": row["cand_id"],
            "lang": row["lang"],
            "split": row.get("split", ""),
            "domain": row.get("domain", ""),
            **label.to_dict(),
        }
        key = (str(row["doc_id"]), str(row["cand_id"]))
        if key not in written_keys:
            results_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            results_handle.flush()
            written_keys.add(key)
        from dataclasses import asdict

        for attempt in client.attempts[before:]:
            accounting_handle.write(json.dumps(asdict(attempt)) + "\n")
        accounting_handle.flush()
        status = "ok" if label.status == "ok" else f"missing ({label.reason})"
        if index % 20 == 0 or index == len(pairs):
            print(
                f"[{index}/{len(pairs)}] {row['doc_id']}/{row['cand_id']}: {status}",
                flush=True,
            )

    elapsed = time.monotonic() - start
    attempts = client.attempts
    tokens_in = sum(a.prompt_tokens or 0 for a in attempts)
    tokens_out = sum(a.completion_tokens or 0 for a in attempts)
    summary = {
        "pairs": len(pairs),
        "cached": cached,
        "missing": missing,
        "errors": errors,
        "attempts": len(attempts),
        "prompt_tokens": tokens_in,
        "completion_tokens": tokens_out,
        "elapsed_seconds": round(elapsed, 1),
        "judge": args.judge,
        "model": args.model,
    }
    results_handle.close()
    accounting_handle.close()
    summary_path = workdir / f"summary-{args.judge}{worker_tag}.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(f"done: {json.dumps(summary, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
