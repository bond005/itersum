#!/usr/bin/env python3
"""H9-D6: базовые константы rescale b = средний сырой F1 случайных пар.

Процедура E4: пул предложений из MIT-чистых текстов выборки (razdel/nltk),
случайные пары (seed 42), 100k пар на язык; b считается на (язык, слой).
Константы E4 не переносятся. Rescale с общей константой монотонен и не
меняет корреляции — только читаемость (H9-D3/H9-D6).

Выход: data/h9-baseline/baseline-{lang}-L{layer}.json с метаданными и хешем.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from itersum.evaluation.gte import load_gte_encoder
from itersum.evaluation.h9_pairs import sentences as split_sentences
from itersum.evaluation.windows import safe_token_ids

PAIRS_PER_LANG = 100_000
SEED = 42
MAX_SENTENCE_TOKENS = 40


def sentence_pool(pairs_file: Path, lang: str) -> list[str]:
    """Предложения MIT-чистых текстов выборки (один язык)."""
    rows = [
        json.loads(line)
        for line in pairs_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    public_prefixes = ("gazeta-", "gazeta-h", "rupara", "enpara")
    pool: list[str] = []
    for row in rows:
        if row["lang"] != lang or not row["doc_id"].startswith(public_prefixes):
            continue
        for field in ("document", "reference", "candidate"):
            text = str(row.get(field) or "")
            if not text.strip():
                continue
            pool.extend(split_sentences(text, lang))
    return pool


def random_pairs(pool: list[str], count: int, seed: int) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    return [
        (rng.choice(pool), rng.choice(pool))
        for _ in range(count)
    ]


def baseline_for_layer(
    pairs: list[tuple[str, str]],
    encoder: Any,
    layer: int,
    max_tokens: int = MAX_SENTENCE_TOKENS,
) -> dict[str, Any]:
    """Средний сырой F1 по парам для одного слоя (оконный путь, uniform)."""
    from itersum.evaluation.windows import windowed_gte_match_layers

    sums = [0.0] * (layer + 1)
    counts = [0] * (layer + 1)
    tokenizer = encoder.tokenizer
    done = 0
    for candidate, reference in pairs:
        if not candidate.strip() or not reference.strip():
            continue
        # короткие предложения: обрезаем до лимита токенов для скорости
        candidate = _truncate_tokens(tokenizer, candidate, max_tokens)
        reference = _truncate_tokens(tokenizer, reference, max_tokens)
        layered = windowed_gte_match_layers(candidate, reference, encoder, limit=8192)
        for index in range(layer + 1):
            _, _, f1 = layered[index]
            sums[index] += f1
            counts[index] += 1
        done += 1
        if done % 5000 == 0:
            print(f"  {done}/{len(pairs)} pairs", flush=True)
    return {
        "procedure": "mean raw F1 over random same-language sentence pairs",
        "pairs": counts[layer],
        "max_sentence_tokens": max_tokens,
        "seed": SEED,
        "mean_f1": [
            sums[index] / counts[index] if counts[index] else 0.0
            for index in range(layer + 1)
        ],
        "weights": "uniform",
    }


def _truncate_tokens(tokenizer: Any, text: str, limit: int) -> str:
    ids = list(safe_token_ids(tokenizer, text))
    if len(ids) <= limit:
        return text
    return str(tokenizer.decode(ids[:limit]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", default="data/h9-selection/pairs.jsonl")
    parser.add_argument("--output-dir", default="data/h9-baseline")
    parser.add_argument("--layer", type=int, default=1)
    parser.add_argument("--langs", default="ru,en")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    encoder = load_gte_encoder(layer=args.layer)
    for lang in args.langs.split(","):
        pool = sentence_pool(Path(args.pairs), lang)
        if len(pool) < 100:
            raise ValueError(f"too few sentences for {lang}: {len(pool)}")
        print(f"{lang}: {len(pool)} sentences -> {PAIRS_PER_LANG} pairs", flush=True)
        pairs = random_pairs(pool, PAIRS_PER_LANG, SEED)
        result = baseline_for_layer(pairs, encoder, args.layer)
        result["lang"] = lang
        result["layer"] = args.layer
        path = output_dir / f"baseline-{lang}-L{args.layer}.json"
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        print(f"  baseline-{lang}-L{args.layer}: mean {result['mean_f1'][-1]:.4f} "
              f"-> {path} ({digest[:16]}…)", flush=True)


if __name__ == "__main__":
    main()
