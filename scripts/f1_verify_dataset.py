"""F1: локальная проверка датасета `bond005/accept` перед публикацией.

Проверяет оба конфига (`ru`, `en`) в `data/f1-corpora/hf/accept`:

1. загрузку через `datasets.load_from_disk` и валидность `dataset_info.json`;
2. схему: `text` (string), `p` (float32), `split` (string),
   `label` (ClassLabel `unacceptable`/`acceptable`);
3. инварианты строк: непустой текст, p ∈ [0, 1], label ∈ {0, 1},
   split ∈ {train, calibration, acceptance}, нет дубликатов текста;
4. детерминизм сплитов: пересчёт хэш-разбиения (80/10/10) по текстам
   совпадает с записанной колонкой `split` построчно;
5. обе метки присутствуют в каждом сплите, доля позитивных близка к
   зафиксированным значениям (ru 0.639, en 0.581) и к средней `p`;
6. стабильность: два независимых чтения дают одинаковый sha256;
7. операционный дым: итерация, батчи, select/shuffle/map, фильтр по сплиту;
8. эмуляцию Hub-пути: конвертация в parquet во временный каталог и загрузка
   через `load_dataset("parquet", ...)` с проверкой схемы и числа строк.

Использование:
    python scripts/f1_verify_dataset.py [--data-dir data/f1-corpora/hf/accept]

Код выхода 0 — все проверки пройдены; иначе — 1 (с перечнем сбоев).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scorers"))

from train.hf_export import label_names  # noqa: E402
from train.split import split_records  # noqa: E402

EXPECTED_SHARES = {"ru": 0.639, "en": 0.580}
SPLIT_NAMES = {"train", "calibration", "acceptance"}
SEED = 42

failures: list[str] = []


def check(condition: bool, message: str) -> None:
    if condition:
        print(f"  ok: {message}")
    else:
        failures.append(message)
        print(f"  FAIL: {message}")


def sha256_of(dataset) -> str:
    digest = hashlib.sha256()
    for row in dataset:
        digest.update(
            json.dumps(
                {
                    "text": row["text"],
                    "p": round(float(row["p"]), 6),
                    "split": row["split"],
                    "label": int(row["label"]),
                },
                ensure_ascii=False,
            ).encode("utf-8")
        )
        digest.update(b"\n")
    return digest.hexdigest()


def verify_config(model: str, model_dir: Path) -> None:
    print(f"\n=== config {model} ({model_dir}) ===")
    from datasets import load_from_disk

    info = json.loads((model_dir / "dataset_info.json").read_text(encoding="utf-8"))
    # datasets ≥ 4.x пишет в dataset_info.json только features/метаданные;
    # разбиение лежит в state.json (`_split`), не в splits.
    check(
        isinstance(info, dict) and set(info.get("features", {})) >= {"text", "p", "split", "label"},
        "dataset_info.json валиден (features на месте)",
    )

    dataset = load_from_disk(str(model_dir))
    negative, positive = label_names(model)

    # 2. Схема.
    expected_features = {"text", "p", "split", "label"}
    check(
        set(dataset.features.keys()) == expected_features,
        f"фичи ровно {sorted(expected_features)}",
    )
    check(
        str(dataset.features["text"].dtype) == "string",
        f"text: {dataset.features['text'].dtype}",
    )
    check(
        str(dataset.features["p"].dtype) == "float32",
        f"p: {dataset.features['p'].dtype}",
    )
    check(
        str(dataset.features["split"].dtype) == "string",
        f"split: {dataset.features['split'].dtype}",
    )
    label_feature = dataset.features["label"]
    check(
        hasattr(label_feature, "names")
        and label_feature.names == [negative, positive],
        f"label: ClassLabel {label_feature.names}",
    )

    # 3. Инварианты строк (батчами, чтобы не гонять 500k раз поштучно).
    bad = {"empty_text": 0, "p_out_of_range": 0, "bad_label": 0, "bad_split": 0}
    seen: set[str] = set()
    duplicates = 0
    for batch in dataset.iter(batch_size=10_000):
        for text, p, split, label in zip(
            batch["text"], batch["p"], batch["split"], batch["label"], strict=True
        ):
            if not isinstance(text, str) or not text.strip():
                bad["empty_text"] += 1
            if not 0.0 <= float(p) <= 1.0:
                bad["p_out_of_range"] += 1
            if int(label) not in (0, 1):
                bad["bad_label"] += 1
            if split not in SPLIT_NAMES:
                bad["bad_split"] += 1
            if text in seen:
                duplicates += 1
            else:
                seen.add(text)
    check(
        all(count == 0 for count in bad.values()) and duplicates == 0,
        f"инварианты строк: {bad}, дубликатов текста {duplicates}",
    )

    # Размер сверяем с файлом разметки (источник экспорта), а не с константой:
    # корпуса пересобираются, и захардкоженное число устаревает первым.
    labels_path = model_dir.parents[2] / model / f"{model}.labels.jsonl"
    if labels_path.exists():
        expected_size = sum(
            1 for line in labels_path.read_text(encoding="utf-8").splitlines() if line.strip()
        )
        check(
            len(dataset) == expected_size,
            f"размер {len(dataset)} == строк разметки {expected_size}",
        )
    else:
        check(len(dataset) > 0, f"размер {len(dataset)} > 0")

    # 4. Детерминизм сплитов: пересчёт должен совпасть построчно.
    records = [{"text": row["text"]} for row in dataset]
    recomputed = split_records(records, SEED, text_of=lambda r: str(r["text"]))
    recomputed_split = {}
    for name, group in (
        ("train", recomputed.train),
        ("calibration", recomputed.calibration),
        ("acceptance", recomputed.acceptance),
    ):
        for record in group:
            recomputed_split[str(record["text"])] = name
    mismatches = sum(
        1
        for row in dataset
        if recomputed_split.get(str(row["text"])) != row["split"]
    )
    check(mismatches == 0, f"пересчёт хэш-сплитов совпал построчно (расхождений {mismatches})")

    split_sizes = {name: 0 for name in SPLIT_NAMES}
    label_counts = {name: {0: 0, 1: 0} for name in SPLIT_NAMES}
    for row in dataset:
        split_sizes[row["split"]] += 1
        label_counts[row["split"]][int(row["label"])] += 1
    total = len(dataset)
    shares = {name: split_sizes[name] / total for name in SPLIT_NAMES}
    check(
        all(abs(shares[name] - expected) < 0.02 for name, expected in
            (("train", 0.8), ("calibration", 0.1), ("acceptance", 0.1))),
        f"доли сплитов { {k: round(v, 3) for k, v in shares.items()} } ≈ 0.8/0.1/0.1",
    )

    # 5. Обе метки в каждом сплите; доля позитивных ≈ зафиксированной и ≈ средней p.
    both_present = all(
        label_counts[name][0] > 0 and label_counts[name][1] > 0
        for name in SPLIT_NAMES
    )
    check(both_present, f"обе метки во всех сплитах: {label_counts}")

    positives = sum(label_counts[name][1] for name in SPLIT_NAMES)
    mean_p = sum(float(row["p"]) for row in dataset) / total
    share = positives / total
    check(
        abs(share - EXPECTED_SHARES[model]) < 0.005,
        f"доля позитивных {share:.3f} ≈ {EXPECTED_SHARES[model]}",
    )
    check(
        abs(share - mean_p) < 0.01,
        f"доля позитивных {share:.3f} ≈ средняя p {mean_p:.3f} (согласованность Бернулли)",
    )

    # 6. Стабильность двух чтений.
    reloaded = load_from_disk(str(model_dir))
    check(
        sha256_of(dataset) == sha256_of(reloaded),
        "два независимых чтения дают одинаковый sha256",
    )

    # 7. Операционный дым.
    try:
        sample = dataset.select(range(1000))
        shuffled = dataset.shuffle(seed=1)
        mapped = dataset.map(lambda row: row, batched=False)
        filtered = dataset.filter(lambda row: row["split"] == "train")
        first = next(iter(dataset))
        check(
            len(sample) == 1000
            and len(shuffled) == len(dataset)
            and len(mapped) == len(dataset)
            and 0 < len(filtered) < len(dataset)
            and str(first["text"]).strip(),
            "операции: select/shuffle/map/filter/iter работают",
        )
        for batch in dataset.iter(batch_size=4096):
            assert len(batch["text"]) > 0
        check(True, "полная побатчевая итерация без сбоев")
    except Exception as exc:  # pragma: no cover - диагностика
        check(False, f"операции упали: {exc!r}")

    # 8. Эмуляция Hub-пути: parquet → load_dataset("parquet", ...).
    try:
        from datasets import load_dataset

        with tempfile.TemporaryDirectory(prefix=f"accept-{model}-") as tmp:
            dataset.to_parquet(Path(tmp) / "rows.parquet")
            hub_like = load_dataset("parquet", data_files=str(Path(tmp) / "rows.parquet"))["train"]
            check(
                len(hub_like) == len(dataset),
                f"parquet-эмуляция Hub: {len(hub_like)} строк == {len(dataset)}",
            )
            check(
                set(hub_like.features.keys()) == expected_features,
                f"parquet-эмуляция Hub: схема {sorted(hub_like.features.keys())}",
            )
            check(
                hub_like.features["label"].names == [negative, positive],
                f"parquet-эмуляция Hub: ClassLabel {hub_like.features['label'].names}",
            )
    except Exception as exc:  # pragma: no cover - диагностика
        check(False, f"parquet-эмуляция Hub упала: {exc!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/f1-corpora/hf/accept"),
        help="каталог с конфигами датасета",
    )
    args = parser.parse_args()

    for model in ("ru", "en"):
        model_dir = args.data_dir / model
        if not (model_dir / "dataset_info.json").exists():
            failures.append(f"{model}: нет dataset_info.json в {model_dir}")
            print(f"  FAIL: {model}: каталог {model_dir} не найден")
            continue
        verify_config(model, model_dir)

    print()
    if failures:
        print(f"ПРОВЕРКА ПРОВАЛЕНА: {len(failures)} сбоев:")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print("ПРОВЕРКА ПРОЙДЕНА: оба конфига корректны.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
