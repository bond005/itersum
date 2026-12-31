#!/usr/bin/env python3
"""H9-D1a: run judge labelling over pilot pairs with progress logs.

Usage:
    ZAI_API_KEY=... python scripts/h9_label.py \
        --pairs data/h9-pilot/pairs.jsonl \
        --workdir reports/h9-pilot --judge glm

The run is resumable: validated labels live in the on-disk cache keyed by
inputs and settings, so a rerun never pays twice (H9-D1a). Progress and
accounting are flushed line by line. Costs use the recorded Z.AI rate card
for glm-5.3-flash (2026-12-31): $0.15/1M input, $0.03/1M cached input,
$0.50/1M output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

from itersum.evaluation.h9_judge import JudgeSettings, load_ragas_prompts, make_labeler

RATE_INPUT = 0.15 / 1_000_000
RATE_CACHED = 0.03 / 1_000_000
RATE_OUTPUT = 0.50 / 1_000_000


def _doc_bucket(doc_id: str, workers: int) -> int:
    """Номер воркера по хешу идентификатора документа (стабильный)."""
    digest = hashlib.sha256(doc_id.encode("utf-8")).digest()
    return int(digest[0]) % workers


def load_pairs(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def estimate_cost(pairs: list[dict[str, Any]], labeler: Any) -> dict[str, Any]:
    """Грубая оценка: по ~3 вызова судьи на кандидата + 2 на документ,
    с документом в промпте (токены: 4 символа ≈ 1 токен)."""
    documents = {(row["doc_id"], row["doc_sha256"]) for row in pairs}
    call_count = len(pairs) * 3 + len(documents) * 2
    doc_tokens = sum(
        len(row["document"]) // 4 for row in pairs if row["cand_id"] == "r"
    )
    answer_tokens = sum(len(row["candidate"]) // 4 for row in pairs)
    prompt_tokens = doc_tokens + answer_tokens
    estimate = {
        "calls": call_count,
        "prompt_tokens_est": prompt_tokens,
        "cost_est_usd": round(prompt_tokens * RATE_INPUT, 3),
    }
    print(f"estimate: {json.dumps(estimate)}", flush=True)
    return estimate


def main() -> None:
    parser = argparse.ArgumentParser(description="H9-D1a: judge labelling run")
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--judge", default="glm")
    parser.add_argument("--endpoint", default="https://api.z.ai/api/paas/v4/")
    parser.add_argument("--model", default="glm-5.3-flash")
    parser.add_argument("--effort", default="high")
    parser.add_argument("--max-tokens", type=int, default=4096)
    # H9-D1a: бюджет декомпозиции утверждений (ризонинг GLM делит лимит с
    # ответом и не отключается; длинные ответы усекались при 4096).
    parser.add_argument("--claim-max-tokens", type=int, default=16384)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--no-thinking",
        action="store_true",
        help="Mistral/vLLM: ризонинг управляется шаблоном (thinking=False)",
    )
    parser.add_argument("--limit", type=int, default=0, help="0 = all pairs")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--worker-index", type=int, default=0)
    args = parser.parse_args()

    api_key = os.environ.get("ZAI_API_KEY", "")
    if not api_key:
        raise SystemExit("ZAI_API_KEY is not set")

    pairs = load_pairs(Path(args.pairs))
    if args.workers > 1:
        # Партиционирование по документам: набор вопросов документа генерирует
        # ровно один воркер (кэш вопросов общий), результаты — пофайлово.
        pairs = [
            row
            for row in pairs
            if _doc_bucket(str(row["doc_id"]), args.workers) == args.worker_index
        ]
    if args.limit:
        pairs = pairs[: args.limit]

    identity = load_ragas_prompts("low", "low", "en")[5]
    settings = JudgeSettings(
        endpoint=args.endpoint,
        api_key=api_key,
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        claim_max_tokens=args.claim_max_tokens,
        reasoning_effort=args.effort,
        thinking=not args.no_thinking,
        prompts_hash=identity,
        max_attempts=args.max_attempts,
    )
    workdir = Path(args.workdir)
    labeler = make_labeler(
        settings, cache_dir=workdir / "cache", judge_name=args.judge
    )
    estimate_cost(pairs, labeler)

    worker_tag = "" if args.workers == 1 else f"-w{args.worker_index}"
    results_path = workdir / f"labels-{args.judge}{worker_tag}.jsonl"
    accounting_path = workdir / f"accounting-{args.judge}{worker_tag}.jsonl"
    workdir.mkdir(parents=True, exist_ok=True)
    # Возобновление: строки, уже записанные в результаты, не пишутся повторно
    # (файл дополняется; кэш сам пропускает оплаченные оценки).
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
        before = len(labeler.client.attempts)
        try:
            label = labeler.label(
                row["doc_id"], row["document"], row["cand_id"], row["candidate"]
            )
            if before == len(labeler.client.attempts):
                cached += 1
            if label.status != "ok":
                missing += 1
        except Exception as error:  # noqa: BLE001 — run must survive and report
            errors += 1
            record = {
                "doc_id": row["doc_id"],
                "cand_id": row["cand_id"],
                "lang": row["lang"],
                "status": "error",
                "error": str(error)[:300],
            }
            key = (str(row["doc_id"]), str(row["cand_id"]))
            if key not in written_keys:
                results_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                results_handle.flush()
                written_keys.add(key)
            print(f"[{index}/{len(pairs)}] error {row['doc_id']}/{row['cand_id']}: "
                  f"{str(error)[:120]}", flush=True)
            continue
        record = {
            "doc_id": row["doc_id"],
            "cand_id": row["cand_id"],
            "lang": row["lang"],
            **label.to_dict(),
        }
        key = (str(row["doc_id"]), str(row["cand_id"]))
        if key not in written_keys:
            results_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            results_handle.flush()
            written_keys.add(key)
        for attempt in labeler.client.attempts[before:]:
            accounting_handle.write(json.dumps(asdict_attempt(attempt)) + "\n")
        accounting_handle.flush()
        status = "ok" if label.status == "ok" else f"missing ({label.reason})"
        if index % 5 == 0 or index == len(pairs):
            print(f"[{index}/{len(pairs)}] {row['doc_id']}/{row['cand_id']}: {status}",
                  flush=True)

    elapsed = time.monotonic() - start
    attempts = labeler.client.attempts
    tokens_in = sum(a.prompt_tokens or 0 for a in attempts)
    tokens_out = sum(a.completion_tokens or 0 for a in attempts)
    cost = round(tokens_in * RATE_INPUT + tokens_out * RATE_OUTPUT, 4)
    summary = {
        "pairs": len(pairs),
        "cached": cached,
        "missing": missing,
        "errors": errors,
        "attempts": len(attempts),
        "prompt_tokens": tokens_in,
        "completion_tokens": tokens_out,
        "cost_usd_est": cost,
        "elapsed_seconds": round(elapsed, 1),
        "judge": args.judge,
        "model": args.model,
    }
    results_handle.close()
    accounting_handle.close()
    (workdir / f"summary-{args.judge}{worker_tag}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(f"done: {json.dumps(summary, ensure_ascii=False)}", flush=True)


def asdict_attempt(attempt: Any) -> dict[str, Any]:
    from dataclasses import asdict

    return asdict(attempt)


if __name__ == "__main__":
    main()
