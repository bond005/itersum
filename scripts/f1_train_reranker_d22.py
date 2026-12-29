"""F1-D22 (final): stratified streaming fine-tune of the pairwise reranker student.

Per-batch pair sampling (the maintainer-confirmed algorithm):
- S1 corpus x corpus (within-language, both non-rucola) — the deployment signal;
- S2 rucola gold-pairs (A from gold-1, B from gold-0, A length-matched to B
  within +-3 words) — the grammar-generalization signal (~25% of pairs);
- S3 rucola x corpus — the cross-scale anchor;
every sampled pair yields both orders (symmetry), the soft target is
sigma((p_B - p_A)/T), the instruction matches the pair language. A virtual
epoch is a fixed number of optimizer steps; validation is a fixed
pre-sampled pair set with corpus and rucola components reported separately;
the best checkpoint is selected on val_rucola (the transfer skill). The
RuCoLA holdout (unseen rows) is never used for training or validation.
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


def load_records(path: Path) -> list[dict[str, object]]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    seen: set[str] = set()
    out: list[dict[str, object]] = []
    for row in rows:
        text = str(row["text"])
        if text in seen:
            continue
        seen.add(text)
        out.append({
            "text": text,
            "p": float(row["p"]),
            "source": str(row.get("source", "")),
            "language": path.stem.split(".")[0],
            "words": len(text.split()),
        })
    return out


def load_gold(path: Path) -> dict[str, int]:
    return {
        str(json.loads(line)["text"]): int(json.loads(line)["gold"])
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def build_val(
    corpus_by_lang: dict[str, list[dict[str, object]]],
    gold1: list[dict[str, object]],
    gold0: list[dict[str, object]],
    size: int,
    rng: np.random.Generator,
    temperature: float,
) -> list[dict[str, object]]:
    """Фиксированная валидация: корпусные пары + информативные gold-пары."""
    examples: list[dict[str, object]] = []

    def emit(row_a, row_b):
        target = float(1.0 / (1.0 + np.exp(-(row_b["p"] - row_a["p"]) / temperature)))
        instruction = INSTRUCTIONS[str(row_a["language"])]
        examples.append({
            "instruction": instruction,
            "text_a": row_a["text"],
            "text_b": row_b["text"],
            "target": target,
            "kind": str(row_a.get("kind", "corpus")),
        })

    half = size // 2
    for _ in range(half):
        language = "ru" if rng.random() < 0.5 else "en"
        pool = corpus_by_lang[language]
        a, b = pool[int(rng.integers(0, len(pool)))], pool[int(rng.integers(0, len(pool)))]
        if a is b:
            continue
        emit(a, b)
        emit(b, a)
    gold1_by_len: dict[int, list[dict[str, object]]] = {}
    for row in gold1:
        gold1_by_len.setdefault(int(row["words"]), []).append(row)
    for _ in range(half):
        b = gold0[int(rng.integers(0, len(gold0)))]
        candidates = [
            row
            for delta in (0, 1, 2, 3)
            for row in gold1_by_len.get(int(b["words"]) + delta, [])
            + gold1_by_len.get(max(int(b["words"]) - delta, 0), [])
        ]
        if candidates:
            a = candidates[int(rng.integers(0, len(candidates)))]
        else:
            a = gold1[int(rng.integers(0, len(gold1)))]
        row_a = dict(a, kind="rucola")
        row_b = dict(b, kind="rucola")
        emit(row_a, row_b)
        emit(row_b, row_a)
    return examples


def sample_pairs(
    corpus_by_lang: dict[str, list[dict[str, object]]],
    corpus_ru_flat: list[dict[str, object]],
    gold1: list[dict[str, object]],
    gold0: list[dict[str, object]],
    rucola_all: list[dict[str, object]],
    gold1_by_len: dict[int, list[dict[str, object]]],
    quotas: tuple[int, int, int],
    rng: np.random.Generator,
) -> list[dict[str, object]]:
    """Стратифицированная выборка пар (каждая -> два примера при эмиссии)."""
    pairs: list[dict[str, object]] = []
    s1, s2, s3 = quotas

    def pair_of(a, b):
        return {
            "text_a": str(a["text"]),
            "text_b": str(b["text"]),
            "p_a": float(a["p"]),
            "p_b": float(b["p"]),
            "language": str(a["language"]),
        }

    for _ in range(s1):
        language = "ru" if rng.random() < 0.5 else "en"
        pool = corpus_by_lang[language]
        a, b = pool[int(rng.integers(0, len(pool)))], pool[int(rng.integers(0, len(pool)))]
        if a is b:
            b = pool[int((int(rng.integers(0, len(pool))) + 1) % len(pool))]
        pairs.append(pair_of(a, b))
    for _ in range(s2):
        b = gold0[int(rng.integers(0, len(gold0)))]
        candidates = [
            row
            for delta in (0, 1, 2, 3)
            for row in gold1_by_len.get(int(b["words"]) + delta, [])
            + gold1_by_len.get(max(int(b["words"]) - delta, 0), [])
        ]
        if candidates:
            a = candidates[int(rng.integers(0, len(candidates)))]
        else:
            a = gold1[int(rng.integers(0, len(gold1)))]
        pairs.append(pair_of(a, b))
    for _ in range(s3):
        rucola_row = rucola_all[int(rng.integers(0, len(rucola_all)))]
        corpus_row = corpus_ru_flat[int(rng.integers(0, len(corpus_ru_flat)))]
        if rng.random() < 0.5:
            pairs.append(pair_of(rucola_row, corpus_row))
        else:
            pairs.append(pair_of(corpus_row, rucola_row))
    return pairs


def emit_examples(pairs: list[dict[str, object]], temperature: float) -> list[dict[str, object]]:
    examples: list[dict[str, object]] = []
    for pair in pairs:
        target = float(
            1.0 / (1.0 + np.exp(-(pair["p_b"] - pair["p_a"]) / temperature))
        )
        instruction = INSTRUCTIONS[str(pair["language"])]
        examples.append({
            "instruction": instruction,
            "text_a": pair["text_a"],
            "text_b": pair["text_b"],
            "target": target,
        })
        examples.append({
            "instruction": instruction,
            "text_a": pair["text_b"],
            "text_b": pair["text_a"],
            "target": 1.0 - target,
        })
    return examples


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default="Alibaba-NLP/gte-multilingual-reranker-base")
    parser.add_argument("--records", required=True, nargs="+", type=Path)
    parser.add_argument("--rucola-gold", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--temperature", type=float, default=0.15)
    parser.add_argument("--quota-s1", type=int, default=5)
    parser.add_argument("--quota-s2", type=int, default=2)
    parser.add_argument("--quota-s3", type=int, default=1)
    parser.add_argument("--steps-per-epoch", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument(
        "--forward-chunk",
        type=int,
        default=0,
        help="split each sampled batch into forward chunks of this size "
        "(0 = no split; halves activation memory while keeping the quotas)",
    )
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=768)
    parser.add_argument("--val-size", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="pass trust_remote_code=True to from_pretrained; required for "
        "transformers < 5.18 (e.g. the legacy cluster vllm_env, see the "
        "model card of gte-multilingual-reranker-base). With transformers "
        ">= 5.18 the 'new' architecture is native and the flag stays off.",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="optional model revision passed to from_pretrained (used on the "
        "legacy cluster to pin the pre-native revision, whose weights are "
        "identical to main but whose config still carries the auto_map)",
    )
    args = parser.parse_args()
    if args.quota_s1 + args.quota_s2 + args.quota_s3 != args.batch_size // 2:
        raise SystemExit(
            f"квоты {args.quota_s1}+{args.quota_s2}+{args.quota_s3} != batch//2 "
            f"({args.batch_size // 2})"
        )

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model,
        revision=args.revision,
        trust_remote_code=args.trust_remote_code,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model,
        num_labels=1,
        revision=args.revision,
        trust_remote_code=args.trust_remote_code,
    ).to(device=device, dtype=torch.float32)
    model.gradient_checkpointing_enable()

    records = [row for path in args.records for row in load_records(path)]
    gold = load_gold(args.rucola_gold)
    corpus_by_lang: dict[str, list[dict[str, object]]] = {"ru": [], "en": []}
    rucola_rows: list[dict[str, object]] = []
    for row in records:
        if row["source"] == "rucola":
            rucola_rows.append(dict(row, kind="rucola"))
        else:
            corpus_by_lang[str(row["language"])].append(dict(row, kind="corpus"))
    for row in rucola_rows:
        if str(row["text"]) not in gold:
            raise SystemExit(f"нет gold для rucola строки {str(row['text'])[:60]!r}")
    # p остаются реальные (насыщенные) значения пула: S2-цели уверены
    # автоматически через sigma((p_B - p_A)/T)
    gold1 = [row for row in rucola_rows if gold[str(row["text"])] == 1]
    gold0 = [row for row in rucola_rows if gold[str(row["text"])] == 0]
    rucola_all = gold1 + gold0
    gold1_by_len: dict[int, list[dict[str, object]]] = {}
    for row in gold1:
        gold1_by_len.setdefault(int(row["words"]), []).append(row)
    corpus_ru_flat = corpus_by_lang["ru"]

    val_rng = np.random.default_rng(args.seed + 1)
    val_examples = build_val(
        corpus_by_lang, gold1, gold0, args.val_size, val_rng, args.temperature
    )
    val_corpus_n = sum(1 for row in val_examples if row["kind"] == "corpus")
    val_rucola_n = sum(1 for row in val_examples if row["kind"] == "rucola")
    print(
        f"pool: corpus ru {len(corpus_by_lang['ru'])} / en {len(corpus_by_lang['en'])} | "
        f"rucola gold1 {len(gold1)} / gold0 {len(gold0)} | "
        f"val_corpus {val_corpus_n} | val_rucola {val_rucola_n} | "
        f"quotas S1/S2/S3 = {args.quota_s1}/{args.quota_s2}/{args.quota_s3} | "
        f"{args.steps_per_epoch} steps/epoch x {args.epochs}",
        flush=True,
    )

    def forward_batch(chunk: list[dict[str, object]]):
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
    total_steps = args.steps_per_epoch * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.03 * total_steps), total_steps)
    rng = np.random.default_rng(args.seed)

    def run_val() -> tuple[float, float, float]:
        model.eval()
        correct_by_kind = {"corpus": 0, "rucola": 0}
        seen_by_kind = {"corpus": 0, "rucola": 0}
        losses: list[float] = []
        with torch.no_grad():
            for start in range(0, len(val_examples), args.batch_size):
                chunk = val_examples[start : start + args.batch_size]
                loss, logits, targets = forward_batch(chunk)
                losses.append(float(loss))
                hits = (logits > 0) == (targets > 0.5)
                for row, hit in zip(chunk, hits.tolist(), strict=True):
                    kind = str(row["kind"])
                    correct_by_kind[kind] += int(hit)
                    seen_by_kind[kind] += 1
        return (
            float(np.mean(losses)),
            correct_by_kind["corpus"] / max(seen_by_kind["corpus"], 1),
            correct_by_kind["rucola"] / max(seen_by_kind["rucola"], 1),
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_rucola = -1.0
    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        losses: list[float] = []
        correct = 0
        seen = 0
        optimizer.zero_grad(set_to_none=True)
        for step in range(args.steps_per_epoch):
            pairs = sample_pairs(
                corpus_by_lang, corpus_ru_flat, gold1, gold0, rucola_all,
                gold1_by_len, (args.quota_s1, args.quota_s2, args.quota_s3), rng,
            )
            chunk = emit_examples(pairs, args.temperature)
            total = len(chunk)
            chunk_size = args.forward_chunk if args.forward_chunk else total
            for start in range(0, total, chunk_size):
                sub = chunk[start : start + chunk_size]
                loss, logits, targets = forward_batch(sub)
                scale = len(sub) / total / args.grad_accum
                (loss * scale).backward()
                losses.append(float(loss.detach()))
                correct += int(((logits > 0).float() == (targets > 0.5).float()).sum())
                seen += len(sub)
            if (step + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
        val_loss, val_corpus_acc, val_rucola_acc = run_val()
        marker = ""
        if val_rucola_acc > best_rucola:
            best_rucola = val_rucola_acc
            marker = " *best*"
            model.save_pretrained(args.out_dir)
            tokenizer.save_pretrained(args.out_dir)
        print(
            f"epoch {epoch}/{args.epochs}: train_ce={np.mean(losses):.4f} "
            f"train_acc={correct / seen:.4f} val_ce={val_loss:.4f} "
            f"val_corpus={val_corpus_acc:.4f} val_rucola={val_rucola_acc:.4f}"
            f"{marker} [{time.perf_counter() - t0:.0f}s]",
            flush=True,
        )
    print(f"best val_rucola: {best_rucola:.4f}; artifacts in {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
