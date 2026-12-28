"""F1-D22: fine-tune gte-multilingual-reranker-base as a pairwise student (streaming pairs).

Two data modes:
- `--pairs-file`: a fixed pre-sampled pair dataset (the pilot mode; bit-exact
  reproducibility through the pair file).
- `--pool-records` (production mode): pairs are sampled ON THE FLY per
  mini-batch from the text pools — every batch is a fresh draw from the
  population of pairs, so pairs practically never repeat (no pair
  memorization; the empirical gradient converges to the population
  gradient). An "epoch" is a fixed number of optimizer steps
  (`--steps-per-epoch`), which also gives frequent validation checkpoints.
  Each sampled pair yields both orders (symmetry augmentation): a batch of
  `batch_size` examples is built from `batch_size // 2` fresh pairs.
  The validation set stays a fixed pre-sampled file (comparable val
  metrics across virtual epochs).

Packing: the query slot carries the instruction plus the first summary, the
passage slot carries the second summary; the scalar logit is trained with
BCE against the soft preference target `P(B>A) = sigma((p_B - p_A)/T)`.

Training: full fine-tune, fp32 weights + autocast bf16 + gradient
checkpointing (designed for the 12 GB local RTX 3060), AdamW lr 2e-5
cosine, best checkpoint by validation pairwise accuracy. Observability:
per-epoch logging with flushes (F1-D18 contract).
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

INSTRUCTIONS = {
    "ru": "Какое из двух резюме грамматически лучше?",
    "en": "Which of the two summaries is grammatically better?",
}


def load_pairs(path: Path) -> list[dict[str, object]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_pool(path: Path) -> list[dict[str, object]]:
    """Тексты + p учителя; пары сэмплируются на лету."""
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    seen: set[str] = set()
    pool: list[dict[str, object]] = []
    for row in rows:
        text = str(row["text"])
        if text in seen:
            continue
        seen.add(text)
        language = str(row.get("language", path.stem.split(".")[0]))
        pool.append({"text": text, "p": float(row["p"]), "language": language})
    return pool


def sample_batch(
    pool: list[dict[str, object]],
    size: int,
    rng: np.random.Generator,
    temperature: float,
) -> list[dict[str, object]]:
    """`size` примеров из свежих пар, оба порядка."""
    examples: list[dict[str, object]] = []
    while len(examples) < size:
        index_a, index_b = int(rng.integers(0, len(pool))), int(rng.integers(0, len(pool)))
        if index_a == index_b:
            continue
        row_a, row_b = pool[index_a], pool[index_b]
        language = str(row_a["language"])
        instruction = INSTRUCTIONS[language]
        target = float(1.0 / (1.0 + np.exp(-(row_b["p"] - row_a["p"]) / temperature)))
        examples.append({
            "instruction": instruction,
            "text_a": row_a["text"],
            "text_b": row_b["text"],
            "target": target,
        })
        examples.append({
            "instruction": instruction,
            "text_a": row_b["text"],
            "text_b": row_a["text"],
            "target": 1.0 - target,
        })
    return examples[:size]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default="Alibaba-NLP/gte-multilingual-reranker-base")
    parser.add_argument("--pairs-file", type=Path, help="fixed pre-sampled pairs (pilot mode)")
    parser.add_argument(
        "--pool-records", nargs="*", type=Path, help="text pools for on-the-fly pairs"
    )
    parser.add_argument("--temperature", type=float, default=0.15)
    parser.add_argument("--steps-per-epoch", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.pairs_file and not args.pool_records:
        raise SystemExit("either --pairs-file or --pool-records is required")

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model, num_labels=1, dtype=torch.float32
    ).to(device)
    model.gradient_checkpointing_enable()

    val_pairs: list[dict[str, object]] = []
    fixed_pairs: list[dict[str, object]] = []
    pool: list[dict[str, object]] = []
    rng = np.random.default_rng(args.seed)
    if args.pairs_file:
        all_pairs = load_pairs(args.pairs_file)
        cutoff = int(len(all_pairs) * 0.95)
        perm = rng.permutation(len(all_pairs))
        fixed_pairs = [all_pairs[index] for index in perm[:cutoff]]
        val_pairs = [all_pairs[index] for index in perm[cutoff:]]
        print(
            f"pilot mode: fixed pairs train {len(fixed_pairs)} | val {len(val_pairs)}",
            flush=True,
        )
    else:
        for path in args.pool_records:
            pool.extend(load_pool(path))
        # валидация фиксированная заранее (сравнимость между эпохами)
        val_rng = np.random.default_rng(args.seed + 1)
        val_pairs = sample_batch(pool, 12000, val_rng, args.temperature)
        print(
            f"streaming mode: pool {len(pool)} texts | fixed val {len(val_pairs)} | "
            f"{args.steps_per_epoch} steps/epoch",
            flush=True,
        )

    def forward_batch(chunk: list[dict[str, object]]) -> tuple[torch.Tensor, torch.Tensor]:
        texts_a = [f"{row['instruction']} {row['text_a']}" for row in chunk]
        texts_b = [str(row["text_b"]) for row in chunk]
        targets = torch.tensor([float(row["target"]) for row in chunk], device=device)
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
            loss = F.binary_cross_entropy_with_logits(logits.float(), targets)
        return loss, logits, targets

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    def run_train() -> tuple[float, float]:
        model.train()
        losses: list[float] = []
        correct = 0
        seen = 0
        optimizer.zero_grad(set_to_none=True)
        for step in range(args.steps_per_epoch):
            chunk = (
                [fixed_pairs[(step * args.batch_size + i) % len(fixed_pairs)]
                 for i in range(args.batch_size)]
                if fixed_pairs
                else sample_batch(pool, args.batch_size, rng, args.temperature)
            )
            loss, logits, targets = forward_batch(chunk)
            (loss / args.grad_accum).backward()
            if (step + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            losses.append(float(loss.detach()))
            correct += int(((logits > 0).float() == (targets > 0.5).float()).sum())
            seen += len(chunk)
            if (step + 1) % 500 == 0:
                print(
                    f"  step {step + 1}/{args.steps_per_epoch}: "
                    f"running_ce={np.mean(losses[-500:]):.4f} "
                    f"running_acc={correct / seen:.4f}",
                    flush=True,
                )
        return float(np.mean(losses)), correct / seen

    def run_val() -> tuple[float, float]:
        model.eval()
        losses: list[float] = []
        correct = 0
        with torch.no_grad():
            for start in range(0, len(val_pairs), args.batch_size):
                chunk = val_pairs[start : start + args.batch_size]
                loss, logits, targets = forward_batch(chunk)
                losses.append(float(loss))
                correct += int(((logits > 0).float() == (targets > 0.5).float()).sum())
        return float(np.mean(losses)), correct / len(val_pairs)

    total_steps = args.steps_per_epoch * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.03 * total_steps), total_steps)

    name = "reranker_d22_fixed" if args.pairs_file else "reranker_d22_stream"
    out_dir = Path(f"/tmp/opencode/f1gen/{name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    best_acc = -1.0
    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        train_loss, train_acc = run_train()
        val_loss, val_acc = run_val()
        marker = ""
        if val_acc > best_acc:
            best_acc = val_acc
            marker = " *best*"
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)
        print(
            f"epoch {epoch}/{args.epochs}: train_ce={train_loss:.4f} val_ce={val_loss:.4f} "
            f"train_acc={train_acc:.4f} val_acc={val_acc:.4f}{marker} "
            f"[{time.perf_counter() - t0:.0f}s]",
            flush=True,
        )
    print(f"best val_acc: {best_acc:.4f}; artifacts in {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
