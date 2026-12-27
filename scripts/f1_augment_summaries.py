"""F1-D15b: синтетическая порча коротких кандидатов для покрытия режимов
ошибок малых моделей (клавиатурные/typo-опечатки, редкие CJK-утечки).

Зачем: в коротких EN-бинах (15–45 слов) текущие генераторы дали почти
только «чистые» тексты (учителя 0.9+), хотя в рантайме малые модели
ошибаются и так. Аугментация перевзвешивает покрытие режимов ошибок на
*реальных* текстах пула — метки всё равно ставят те же учителя
(f1_label_summaries.py). Частота CJK откалибрована по измеренной в пулах
(RU×meno — 0.71% строк, EN×ruadapt — 0.16%).

Вход — generation-style JSONL (поле ``response``, как в файлах
``summary_responses_*``); выход — такой же файл с добавленными полями
``aug`` (метод, seed, флаг CJK) для провенанса; разметка — штатная.

Usage:
    python scripts/f1_augment_summaries.py \
        --source data/f1-corpora/en/summary_responses_en_meno_tiny.jsonl \
        --out data/f1-corpora/en/summary_responses_en_augmented.jsonl \
        --per-bin "15-21:500,22-30:900,31-45:2200" \
        --seed 20261226 --min-aug 1 --max-aug 2 --cjk-rate 0.005
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

from augmentex import CharAug

_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
_CJK_POOL = ("的", "中", "是", "了", "在", "和", "为")  # частые токены утечек Qwen-семейства

_LENGTH_BINS: tuple[tuple[int, int], ...] = (
    (3, 4), (5, 6), (7, 9), (10, 14), (15, 21), (22, 30), (31, 45), (46, 60),
    (61, 100), (101, 200), (201, 400), (401, 1000),
    (1001, 2000), (2001, 100000),
)


def bin_of(words: int) -> str | None:
    for low, high in _LENGTH_BINS:
        if low <= words <= high:
            return f"{low}-{high}"
    return None


def corrupt_row(
    text: str,
    seed: int | str,
    min_aug: int,
    max_aug: int,
    cjk_rate: float,
    lang: str = "eng",
) -> dict[str, object]:
    """Одна порча: CharAug с посевом перед вызовом + редкая CJK-инъекция.

    Детерминизм: augmentex при ``random_seed=None`` берёт энтропию, поэтому
    внутрь передаётся производный от (seed, text) номер, и глобальный ГСЧ
    сеется тем же числом перед каждым вызовом (проверено тестом). CJK
    заменяет одно слово — тип утечки китайско-базированных моделей
    (Qwen-семейство), частота откалибрована по измеренной в пулах.
    """
    row_seed = random.Random(f"{seed}:{text}").randrange(2**31)
    rng = random.Random(f"{seed}:{text}")
    if max_aug > 0:
        random.seed(row_seed)
        augmenter = CharAug(lang=lang, random_seed=row_seed, min_aug=min_aug, max_aug=max_aug)
        random.seed(row_seed)
        corrupted = augmenter.augment(text)
    else:
        corrupted = text
    injected = False
    if rng.random() < cjk_rate:
        words = corrupted.split()
        if words:
            position = rng.randrange(len(words))
            words[position] = rng.choice(_CJK_POOL)
            corrupted = " ".join(words)
            injected = True
    return {
        "response": corrupted,
        "query": text,
        "aug": {
            "seed": seed,
            "min_aug": min_aug,
            "max_aug": max_aug,
            "cjk": injected,
            "cjk_rate": cjk_rate,
        },
    }


def select_rows(
    rows: list[dict[str, object]], per_bin: dict[str, int], seed: int
) -> dict[str, list[dict[str, object]]]:
    """Детерминированный выбор базовых строк по бинам: min(цель, доступно)."""
    buckets: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        index = bin_of(len(str(row.get("response", "")).split()))
        if index is not None:
            buckets.setdefault(index, []).append(row)
    picked: dict[str, list[dict[str, object]]] = {}
    for index, target in per_bin.items():
        pool = buckets.get(index, [])
        if target <= 0 or not pool:
            picked[index] = []
            continue
        order = list(range(len(pool)))
        random.Random(f"{seed}:{index}").shuffle(order)
        picked[index] = [pool[position] for position in sorted(order[:target])]
    return picked


def run(
    source: Path,
    out: Path,
    seed: int,
    per_bin: dict[str, int],
    min_aug: int,
    max_aug: int,
    cjk_rate: float,
) -> int:
    """Прочитать пул, выбрать по бинам, испортить и записать. → число строк."""
    rows: list[dict[str, object]] = []
    skipped = 0
    for number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            skipped += 1
            print(f"warning: {source.name}:{number}: не-JSON строка пропущена", flush=True)
    if skipped:
        print(f"warning: {source.name}: пропущено не-JSON строк: {skipped}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with out.open("w", encoding="utf-8") as handle:
        for index, bucket in select_rows(rows, per_bin, seed).items():
            for offset, base in enumerate(bucket):
                base_text = str(base.get("response", ""))
                row = corrupt_row(
                    base_text, f"{seed}:{index}:{offset}", min_aug, max_aug, cjk_rate
                )
                row["aug"]["bin"] = index
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                written += 1
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    meta = {
        "source": str(source),
        "seed": seed,
        "per_bin": per_bin,
        "min_aug": min_aug,
        "max_aug": max_aug,
        "cjk_rate": cjk_rate,
        "rows": written,
        "sha256": digest,
    }
    Path(str(out) + ".meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"augmented: {written} rows -> {out} (sha256 {digest[:16]}…)", flush=True)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--per-bin",
        required=True,
        help='цели по бинам длины: "15-21:500,22-30:900,31-45:2200"',
    )
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument("--min-aug", type=int, default=1)
    parser.add_argument("--max-aug", type=int, default=2)
    parser.add_argument("--cjk-rate", type=float, default=0.005)
    args = parser.parse_args()

    per_bin: dict[str, int] = {}
    for part in args.per_bin.split(","):
        index, _, target = part.partition(":")
        per_bin[index.strip()] = int(target)
    run(
        source=args.source,
        out=args.out,
        seed=args.seed,
        per_bin=per_bin,
        min_aug=args.min_aug,
        max_aug=args.max_aug,
        cjk_rate=args.cjk_rate,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
