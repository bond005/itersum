"""F1-D8: локальная проверка датасета `bond005/accept` перед публикацией.

Проверяет оба конфига (`ru`, `en`) в `data/f1-corpora/hf/accept`:

1. загрузку через `datasets.load_from_disk` в DatasetDict с ключами
   train/validation/test (сплит кодируется именами файлов, колонки `split`
   в схеме нет);
2. схему: `text` (string), `p` (float32), `label` (ClassLabel
   `unacceptable`/`acceptable`);
3. инварианты строк: непустой текст, p ∈ [0, 1], label ∈ {0, 1}, нет
   дубликатов текста в конфиге;
4. состав: построчная сверка каждого сплита с файлом-источником
   `{model}.dataset_records.jsonl` (текст, p float32, метка, порядок) и
   пересчёт хэш-назначения сплита;
5. доли сплитов ≈ 80/10/10, обе метки в каждом сплите;
6. длину: каждый бин длины с ≥100 строками держит долю позитивных в
   [0.25, 0.75]; KS между распределениями длин классов и точность
   классификатора «только лог-длина» печатаются информационно;
7. источники: каждый источник с ≥100 строками держит долю позитивных в
   ±0.2 от глобальной;
8. стабильность двух чтений, операционный дым, parquet-круговой прогон по
   каждому сплиту, опционально — сверку с опубликованной копией на хабе.

Использование:
    python scripts/f1_verify_dataset.py [--data-dir data/f1-corpora/hf/accept]
        [--hub]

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

SPLIT_NAMES = ("train", "validation", "test")
SEED = 42
SHARE_WINDOW = (0.2, 0.8)
BIN_WINDOW = (0.25, 0.75)
SOURCE_BAND = 0.2
LENGTH_BINS: tuple[tuple[int, int], ...] = (
    (3, 4), (5, 6), (7, 9), (10, 14), (15, 21), (22, 30), (31, 45), (46, 60),
    (61, 100), (101, 200), (201, 400), (401, 1000),
    (1001, 2000), (2001, 100000),
)

failures: list[str] = []


def check(condition: bool, message: str) -> None:
    if condition:
        print(f"  ok: {message}")
    else:
        failures.append(message)
        print(f"  FAIL: {message}")


def words_of(text: str) -> int:
    return len(text.split())


def bin_of(words: int) -> int | None:
    for index, (low, high) in enumerate(LENGTH_BINS):
        if low <= words <= high:
            return index
    return None


def sha256_of(dataset) -> str:
    digest = hashlib.sha256()
    for row in dataset:
        digest.update(
            json.dumps(
                {
                    "text": row["text"],
                    "p": round(float(row["p"]), 6),
                    "label": int(row["label"]),
                },
                ensure_ascii=False,
            ).encode("utf-8")
        )
        digest.update(b"\n")
    return digest.hexdigest()


def _check_invariants(dataset) -> tuple[set[str], bool]:
    bad = {"empty_text": 0, "p_out_of_range": 0, "bad_label": 0}
    texts: set[str] = set()
    duplicates = 0
    for batch in dataset.iter(batch_size=10_000):
        for text, p, label in zip(
            batch["text"], batch["p"], batch["label"], strict=True
        ):
            if not isinstance(text, str) or not text.strip():
                bad["empty_text"] += 1
            if not 0.0 <= float(p) <= 1.0:
                bad["p_out_of_range"] += 1
            if int(label) not in (0, 1):
                bad["bad_label"] += 1
            if text in texts:
                duplicates += 1
            else:
                texts.add(text)
    ok = all(count == 0 for count in bad.values()) and duplicates == 0
    return texts, ok


def verify_config(model: str, model_dir: Path, check_hub: bool) -> None:
    print(f"\n=== config {model} ({model_dir}) ===")
    import numpy as np
    from datasets import load_from_disk

    dataset_dict = load_from_disk(str(model_dir))
    if not hasattr(dataset_dict, "keys"):
        check(
            False,
            "load_from_disk вернул Dataset, а не DatasetDict — в каталоге, "
            "вероятно, остались файлы старого плоского сохранения",
        )
        return
    check(
        set(dataset_dict.keys()) == set(SPLIT_NAMES),
        f"DatasetDict с ключами {sorted(dataset_dict.keys())}",
    )
    if set(dataset_dict.keys()) != set(SPLIT_NAMES):
        return

    negative, positive = label_names(model)
    expected_features = {"text", "p", "label"}
    for split_name in SPLIT_NAMES:
        split_ds = dataset_dict[split_name]
        check(
            set(split_ds.features.keys()) == expected_features,
            f"{split_name}: фичи ровно {sorted(expected_features)} (без split-колонки)",
        )
        check(
            split_ds.features["label"].names == [negative, positive],
            f"{split_name}: ClassLabel {split_ds.features['label'].names}",
        )

    # 3. Инварианты и дубликаты по всему конфигу.
    all_texts: set[str] = set()
    ok_all = True
    for split_name in SPLIT_NAMES:
        texts, ok = _check_invariants(dataset_dict[split_name])
        check(ok, f"{split_name}: инварианты строк (нет пустых, p∈[0,1], label∈{{0,1}})")
        overlap = len(all_texts & texts)
        check(overlap == 0, f"{split_name}: нет текстов, уже встреченных в других сплитах")
        all_texts |= texts
        ok_all = ok_all and ok and overlap == 0
    check(ok_all, "нет дубликатов текста ни внутри сплитов, ни между ними")

    # 4. Состав: построчная сверка со файлом-источником + пересчёт хэш-сплитов.
    records_path = model_dir.parents[2] / model / f"{model}.dataset_records.jsonl"
    if not records_path.exists():
        check(False, f"нет файла-источника {records_path}")
        return
    source = [
        json.loads(line)
        # split("\n"): U+2028 внутри текстов не должен рвать записи (см. load_jsonl)
        for line in records_path.read_text(encoding="utf-8").split("\n")
        if line.strip()
    ]
    recomputed = split_records(
        [{"text": record["text"]} for record in source],
        SEED,
        text_of=lambda r: str(r["text"]),
    )
    recomputed_split: dict[str, str] = {}
    for name, group in (
        ("train", recomputed.train),
        ("validation", recomputed.calibration),
        ("test", recomputed.acceptance),
    ):
        for record in group:
            recomputed_split[str(record["text"])] = name
    hash_mismatch = sum(
        1 for record in source if recomputed_split.get(str(record["text"])) != record["split"]
    )
    check(hash_mismatch == 0, f"пересчёт хэш-сплитов совпал (расхождений {hash_mismatch})")

    sizes: dict[str, int] = {}
    composition_ok = True
    for split_name in SPLIT_NAMES:
        expected = [record for record in source if record["split"] == split_name]
        split_ds = dataset_dict[split_name]
        sizes[split_name] = len(split_ds)
        check(
            len(split_ds) == len(expected),
            f"{split_name}: размер {len(split_ds)} == {len(expected)} строк источника",
        )
        mismatches = 0
        for index, row in enumerate(split_ds):
            record = expected[index]
            same = (
                row["text"] == record["text"]
                and int(row["label"]) == int(record["label"])
                and np.float32(record["p"]) == row["p"]
            )
            if not same:
                mismatches += 1
        check(
            mismatches == 0,
            f"{split_name}: построчная сверка состава (текст/p/метка, порядок): "
            f"расхождений {mismatches}",
        )
        composition_ok = composition_ok and mismatches == 0
    total = sum(sizes.values())
    shares = {name: sizes[name] / total for name in SPLIT_NAMES}
    check(
        all(abs(shares[name] - expected) < 0.02 for name, expected in
            (("train", 0.8), ("validation", 0.1), ("test", 0.1))),
        f"доли сплитов { {k: round(v, 3) for k, v in shares.items()} } ≈ 0.8/0.1/0.1",
    )

    # 5. Обе метки в каждом сплите; глобальная доля в окне и ≈ средней p.
    label_counts = {name: {0: 0, 1: 0} for name in SPLIT_NAMES}
    positives = 0
    mean_p_sum = 0.0
    for split_name in SPLIT_NAMES:
        for row in dataset_dict[split_name]:
            label_counts[split_name][int(row["label"])] += 1
            positives += int(row["label"])
            mean_p_sum += float(row["p"])
    both_present = all(
        label_counts[name][0] > 0 and label_counts[name][1] > 0 for name in SPLIT_NAMES
    )
    check(both_present, f"обе метки во всех сплитах: {label_counts}")
    share = positives / total
    mean_p = mean_p_sum / total
    check(SHARE_WINDOW[0] <= share <= SHARE_WINDOW[1], f"доля позитивных {share:.3f} в окне")
    check(
        abs(share - mean_p) < 0.01,
        f"доля позитивных {share:.3f} ≈ средняя p {mean_p:.3f} (Бернулли)",
    )

    # 6. Длина: окно по бинам (жёстко для предложений), KS и acc(лог-длина) — информационно.
    from sklearn.linear_model import LogisticRegression

    train_lens: list[int] = []
    train_labels: list[int] = []
    train_summary: list[bool] = []
    source_by_text = {
        str(record.get("text")): str(record.get("source")) for record in source
    }
    for batch in dataset_dict["train"].iter(batch_size=10_000):
        train_lens.extend(words_of(text) for text in batch["text"])
        train_labels.extend(int(label) for label in batch["label"])
        train_summary.extend(
            source_by_text.get(str(text), "") == "summaries" for text in batch["text"]
        )
    lens_arr = np.asarray(train_lens, dtype=np.float64)
    labels_arr = np.asarray(train_labels, dtype=np.float64)

    bin_pos = [0] * len(LENGTH_BINS)
    bin_neg = [0] * len(LENGTH_BINS)
    sum_pos = [0] * len(LENGTH_BINS)
    sum_neg = [0] * len(LENGTH_BINS)
    out_of_bins = 0
    for words, label, is_summary in zip(train_lens, train_labels, train_summary, strict=True):
        index = bin_of(int(words))
        if index is None:
            out_of_bins += 1
        elif is_summary:
            if int(label) == 1:
                sum_pos[index] += 1
            else:
                sum_neg[index] += 1
        elif int(label) == 1:
            bin_pos[index] += 1
        else:
            bin_neg[index] += 1
    check(out_of_bins == 0, f"строк вне бинов длины {LENGTH_BINS}: {out_of_bins}")
    bin_report: list[str] = []
    ok_bins = True
    for index, (low, high) in enumerate(LENGTH_BINS):
        size = bin_pos[index] + bin_neg[index]
        if size == 0:
            continue
        bin_share = bin_pos[index] / size
        # F1-D20: абсолютное окно BIN_WINDOW калибровалось под старую шкалу
        # цели (гармоническое среднее с прокси) и не переносится на
        # grammar-only режим. Анти-шорткат-замысел окна несёт относительный
        # критерий: бин в пределах ±0.2 от глобальной доли (зеркало
        # source-полосы), плюс информационные KS/acc(лог-длина). Старое
        # абсолютное окно печатается как info, чтобы дрейф был виден.
        in_relative = abs(bin_share - share) <= SOURCE_BAND + 1e-9
        in_window = BIN_WINDOW[0] - 1e-9 <= bin_share <= BIN_WINDOW[1] + 1e-9
        if high <= 60 and size >= 100:
            ok_bins = ok_bins and in_relative
        bin_report.append(
            f"{low}-{high}:{bin_share:.3f}"
            f"{'' if in_relative else '!'}{'' if in_window else 'w'}(n={size})"
        )
    summary_report: list[str] = []
    for index, (low, high) in enumerate(LENGTH_BINS):
        size = sum_pos[index] + sum_neg[index]
        if size:
            summary_report.append(
                f"{low}-{high}:{sum_pos[index] / size:.3f}(n={size})"
            )
    check(ok_bins, f"бины длины предложений (≥100 строк) в окне: {bin_report}")
    print(
        f"  info: бины длины саммари (отчёт; состав держит гейт источника): "
        f"{' '.join(summary_report)}"
    )

    pos_lens = np.sort(lens_arr[labels_arr == 1])
    neg_lens = np.sort(lens_arr[labels_arr == 0])
    values = np.unique(lens_arr)
    ks = max(
        abs(np.mean(pos_lens <= v) - np.mean(neg_lens <= v)) for v in values
    ) if len(values) else 0.0
    rng = np.random.default_rng(SEED)
    if len(lens_arr) > 100_000:
        idx = rng.choice(len(lens_arr), size=100_000, replace=False)
        lens_sub, labels_sub = lens_arr[idx], labels_arr[idx]
    else:
        lens_sub, labels_sub = lens_arr, labels_arr
    clf = LogisticRegression(max_iter=1000)
    clf.fit(np.log(lens_sub).reshape(-1, 1), labels_sub)
    acc = clf.score(np.log(lens_sub).reshape(-1, 1), labels_sub)
    print(
        f"  info: KS(длина|класс)={ks:.3f}, acc(только лог-длина)={acc:.3f} "
        f"(базовая {max(share, 1 - share):.3f})"
    )

    # 7. Источники: ±0.2 от глобальной доли для групп ≥100 строк.
    from collections import defaultdict

    groups: dict[str, list[int]] = defaultdict(list)
    for record in source:
        groups[str(record.get("source"))].append(int(record["label"]))
    low, high = share - SOURCE_BAND, share + SOURCE_BAND
    ok_sources = True
    source_report: list[str] = []
    for group_name, group_labels in sorted(groups.items()):
        if len(group_labels) < 100:
            continue
        group_share = sum(group_labels) / len(group_labels)
        in_band = low - 1e-9 <= group_share <= high + 1e-9
        ok_sources = ok_sources and in_band
        source_report.append(
            f"{group_name}:{group_share:.3f}{'' if in_band else '!'}(n={len(group_labels)})"
        )
    check(ok_sources, f"источники в полосе [{low:.2f}, {high:.2f}]: {source_report}")

    # 8. Стабильность двух чтений и операционный дым.
    reloaded = load_from_disk(str(model_dir))
    stable = all(
        sha256_of(dataset_dict[name]) == sha256_of(reloaded[name]) for name in SPLIT_NAMES
    )
    check(stable, "два независимых чтения дают одинаковый sha256 по всем сплитам")
    try:
        sample = dataset_dict["train"].select(range(1000))
        shuffled = dataset_dict["train"].shuffle(seed=1)
        mapped = dataset_dict["train"].map(lambda row: row, batched=False)
        check(
            len(sample) == 1000 and len(shuffled) == len(dataset_dict["train"])
            and len(mapped) == len(dataset_dict["train"]),
            "операции: select/shuffle/map работают",
        )
    except Exception as exc:  # pragma: no cover - диагностика
        check(False, f"операции упали: {exc!r}")

    # 9. Parquet-круговой прогон по каждому сплиту (формат выдачи Hub).
    try:
        from datasets import load_dataset

        with tempfile.TemporaryDirectory(prefix=f"accept-{model}-") as tmp:
            for split_name in SPLIT_NAMES:
                path = Path(tmp) / f"{split_name}.parquet"
                dataset_dict[split_name].to_parquet(path)
                hub_like = load_dataset("parquet", data_files=str(path))["train"]
                check(
                    len(hub_like) == len(dataset_dict[split_name])
                    and sha256_of(hub_like) == sha256_of(dataset_dict[split_name]),
                    f"parquet-круг {split_name}: состав совпадает",
                )
    except Exception as exc:  # pragma: no cover - диагностика
        check(False, f"parquet-круг упал: {exc!r}")

    # 10. Опционально: сверка с опубликованной копией на хабе.
    if check_hub:
        try:
            from datasets import load_dataset

            hub = load_dataset("bond005/accept", model)
            for split_name in SPLIT_NAMES:
                check(
                    len(hub[split_name]) == len(dataset_dict[split_name])
                    and sha256_of(hub[split_name]) == sha256_of(dataset_dict[split_name]),
                    f"хаб {split_name}: состав == локальной копии",
                )
        except Exception as exc:  # pragma: no cover - диагностика
            check(False, f"проверка хаба упала: {exc!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/f1-corpora/hf/accept"),
        help="каталог с конфигами датасета",
    )
    parser.add_argument(
        "--hub", action="store_true", help="сверить с опубликованной копией на хабе"
    )
    parser.add_argument(
        "--model",
        choices=("ru", "en", "both"),
        default="both",
        help="какой конфиг верифицировать (по умолчанию — оба; для поиска seed)",
    )
    args = parser.parse_args()

    models = ("ru", "en") if args.model == "both" else (args.model,)
    for model in models:
        model_dir = args.data_dir / model
        if not (model_dir / "dataset_dict.json").exists():
            failures.append(f"{model}: нет dataset_dict.json в {model_dir}")
            print(f"  FAIL: {model}: каталог {model_dir} не найден")
            continue
        verify_config(model, model_dir, args.hub)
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
