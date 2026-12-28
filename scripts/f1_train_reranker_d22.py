"""F1-D22: fine-tune gte-multilingual-reranker-base as a pairwise student.

Input: the pair dataset from `f1_build_pairs_d22.py` (language, instruction,
text_a, text_b, target). Packing: the query slot carries the instruction
plus the first summary, the passage slot carries the second summary; the
scalar logit is trained with BCE against the soft preference target.

Training: full fine-tune, bf16 + gradient checkpointing (designed for the
12 GB local RTX 3060), AdamW lr 2e-5 cosine, validation pairwise accuracy
per epoch, best checkpoint kept. Observability: per-epoch logging with
flushes (F1-D18 contract).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F  # noqa: N812
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)


def load_pairs(path: Path) -> list[dict[str, object]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default="Alibaba-NLP/gte-multilingual-reranker-base")
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--val", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-val-acc", type=float, default=0.0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    # fp32-веса + autocast bf16: чистый bf16-оптимизатор нестабилен для full-FT
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model, num_labels=1, dtype=torch.float32
    ).to(device)
    model.gradient_checkpointing_enable()
    model.train()

    train_pairs = load_pairs(args.train)
    val_pairs = load_pairs(args.val)
    print(f"train {len(train_pairs)} | val {len(val_pairs)} pairs", flush=True)

    def run_epoch(pairs: list[dict[str, object]], train: bool) -> float:
        rng = np.random.default_rng(args.seed)
        order = rng.permutation(len(pairs)) if train else np.arange(len(pairs))
        losses: list[float] = []
        correct = 0
        optimizer.zero_grad(set_to_none=True)
        step_in_accum = 0
        for start in range(0, len(pairs), args.batch_size):
            chunk = [pairs[index] for index in order[start : start + args.batch_size]]
            texts_a = [f"{row['instruction']} {row['text_a']}" for row in chunk]
            texts_b = [str(row["text_b"]) for row in chunk]
            targets = torch.tensor(
                [float(row["target"]) for row in chunk], device=device
            )
            batch = tokenizer(
                texts_a,
                text_pair=texts_b,
                padding=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            ).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**batch).logits.view(-1)
                loss = F.binary_cross_entropy_with_logits(
                    logits.float(), targets
                )
            if train:
                (loss / args.grad_accum).backward()
                step_in_accum += 1
                if step_in_accum == args.grad_accum or start + args.batch_size >= len(pairs):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    step_in_accum = 0
            losses.append(float(loss.detach()))
            correct += int(((logits > 0).float() == (targets > 0.5).float()).sum())
        return float(np.mean(losses)), correct / len(pairs)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = (len(train_pairs) // (args.batch_size * args.grad_accum) + 1) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.03 * total_steps), total_steps)

    best_acc = -1.0
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        train_loss, train_acc = run_epoch(train_pairs, train=True)
        model.eval()
        with torch.no_grad():
            val_loss, val_acc = run_epoch(val_pairs, train=False)
        marker = ""
        if val_acc > best_acc:
            best_acc = val_acc
            marker = " *best*"
            model.save_pretrained(args.out_dir)
            tokenizer.save_pretrained(args.out_dir)
        print(
            f"epoch {epoch}/{args.epochs}: train_ce={train_loss:.4f} val_ce={val_loss:.4f} "
            f"train_acc={train_acc:.4f} val_acc={val_acc:.4f}{marker} "
            f"[{time.perf_counter() - t0:.0f}s]",
            flush=True,
        )
    if args.save_val_acc > 0 and best_acc < args.save_val_acc:
        print(
            f"WARNING: best val_acc {best_acc:.4f} below {args.save_val_acc}",
            flush=True,
        )
    print(f"best val_acc: {best_acc:.4f}; artifacts in {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
