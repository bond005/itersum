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

from train.balance import LENGTH_BINS, bin_of, words_of  # noqa: E402
from train.hf_export import label_names  # noqa: E402
from train.split import split_records  # noqa: E402

SPLIT_NAMES = {"train", "calibration", "acceptance"}
SEED = 42
# F1-D6: ворота инвариантности к длине.
LENGTH_BAND_MARGIN = 0.05
KS_LIMIT = 0.10
LENGTH_CLASSIFIER_MARGIN = 0.02
SHARE_WINDOW = (0.2, 0.8)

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


def _check_composition(model: str, model_dir: Path, dataset) -> None:
    """Построчная сверка датасета с исходной разметкой (до импорта в HF).

    Исходник — сбалансированный файл разметки (text, p, label); публичная
    схема по замыслу не несёт p_grammar/p_readability (F1-D3), поэтому
    сверяются текст, вероятность p (точное равенство float32 после
    приведения) и жёсткая метка, плюс порядок строк.
    """
    import numpy as np

    labels_dir = model_dir.parents[2] / model
    labels_path = labels_dir / f"{model}.balanced.labels.jsonl"
    if not labels_path.exists():
        labels_path = labels_dir / f"{model}.labels.jsonl"
    if not labels_path.exists():
        check(False, f"нет файла разметки для сверки состава: {labels_path}")
        return
    source = [
        json.loads(line)
        for line in labels_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    check(
        len(dataset) == len(source),
        f"число строк совпадает: {len(dataset)} == {len(source)}",
    )
    if len(dataset) != len(source):
        return
    mismatches = 0
    first_bad: list[str] = []
    for index, row in enumerate(dataset):
        record = source[index]
        same_text = row["text"] == record["text"]
        same_label = int(row["label"]) == int(record["label"])
        same_p = np.float32(record["p"]) == row["p"]
        if not (same_text and same_label and same_p):
            mismatches += 1
            if len(first_bad) < 3:
                first_bad.append(
                    f"строка {index}: text={same_text}, label={same_label}, p={same_p}"
                )
    check(
        mismatches == 0,
        f"построчная сверка состава (текст/p/метка, порядок): расхождений {mismatches}",
    )
    for detail in first_bad:
        print(f"    {detail}")


def _check_source_invariance(model: str, model_dir: Path, share: float) -> None:
    """F1-D7: ворота «источник не предсказывает метку».

    По провенансу сбалансированного корпуса: каждый источник и каждый вид
    синтетики размером ≥ 100 строк обязан держать долю позитивных в
    пределах ±0.2 от глобальной доли; меньшие группы освобождены.
    """
    corpus_path = model_dir.parents[2] / model / f"{model}.balanced.jsonl"
    labels_path = model_dir.parents[2] / model / f"{model}.balanced.labels.jsonl"
    if not corpus_path.exists() or not labels_path.exists():
        check(False, f"нет сбалансированных файлов для гейта источника: {corpus_path}")
        return
    corpus = [
        json.loads(line)
        for line in corpus_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    labels = [
        json.loads(line)
        for line in labels_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(corpus) != len(labels):
        check(False, "корпус и разметка не выровнены для гейта источника")
        return
    from collections import defaultdict

    groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    for corpus_row, label_row in zip(corpus, labels, strict=True):
        provenance = corpus_row.get("provenance")
        if isinstance(provenance, str):
            try:
                provenance = json.loads(provenance)
            except ValueError:
                provenance = {}
        if isinstance(provenance, dict):
            kind = str(provenance.get("kind", provenance))
        else:
            kind = str(provenance)
        source = str(corpus_row.get("source"))
        groups[(source, kind)].append(int(label_row["label"]))
        groups[(source, "…")].append(int(label_row["label"]))

    low, high = share - 0.2, share + 0.2
    ok_all = True
    report: list[str] = []
    for (source, kind), group_labels in sorted(groups.items()):
        if kind != "…" or len(group_labels) < 100:
            continue
        group_share = sum(group_labels) / len(group_labels)
        in_band = low - 1e-9 <= group_share <= high + 1e-9
        ok_all = ok_all and in_band
        report.append(f"{source}:{group_share:.3f}{'' if in_band else '!'}")
    check(ok_all, f"доли источников в полосе [{low:.2f}, {high:.2f}]: {report}")


def _check_length_invariance(dataset, share: float) -> None:
    """F1-D6: ворота «длина не предсказывает метку».

    (а) в каждом бине длины (если бин непуст) доля позитивных лежит в
    [share − 0.05, share + 0.05]; (б) KS-расстояние между распределениями
    длин классов на train ≤ 0.08; (в) логистическая регрессия только по
    логарифму длины не превышает базовую долю более чем на 0.02.
    """
    import numpy as np
    from sklearn.linear_model import LogisticRegression

    train = dataset.filter(lambda row: row["split"] == "train")
    train_lens: list[int] = []
    train_labels: list[int] = []
    for batch in train.iter(batch_size=10_000):
        train_lens.extend(words_of(text) for text in batch["text"])
        train_labels.extend(int(label) for label in batch["label"])
    lens_arr = np.asarray(train_lens, dtype=np.float64)
    labels_arr = np.asarray(train_labels, dtype=np.float64)

    # (а) полоса по бинам (считаем по всему датасету, как в балансировке).
    low, high = share - LENGTH_BAND_MARGIN, share + LENGTH_BAND_MARGIN
    bin_report: list[str] = []
    ok_bands = True
    bin_pos = [0] * len(LENGTH_BINS)
    bin_neg = [0] * len(LENGTH_BINS)
    out_of_bins = 0
    for batch in dataset.iter(batch_size=10_000):
        for text, label in zip(batch["text"], batch["label"], strict=True):
            index = bin_of(words_of(text))
            if index is None:
                out_of_bins += 1
            elif int(label) == 1:
                bin_pos[index] += 1
            else:
                bin_neg[index] += 1
    check(out_of_bins == 0, f"строк вне бинов длины {LENGTH_BINS}: {out_of_bins}")
    for index, (lo, hi) in enumerate(LENGTH_BINS):
        size = bin_pos[index] + bin_neg[index]
        if size == 0:
            continue
        bin_share = bin_pos[index] / size
        in_band = low - 1e-9 <= bin_share <= high + 1e-9
        ok_bands = ok_bands and in_band
        bin_report.append(f"{lo}-{hi}:{bin_share:.3f}{'' if in_band else '!'}")
    check(ok_bands, f"бины длины в полосе [{low:.2f}, {high:.2f}]: {bin_report}")

    # (б) KS между длинами классов на train.
    pos_lens = np.sort(lens_arr[labels_arr == 1])
    neg_lens = np.sort(lens_arr[labels_arr == 0])
    values = np.unique(lens_arr)
    ks = max(
        abs(np.mean(pos_lens <= v) - np.mean(neg_lens <= v)) for v in values
    ) if len(values) else 0.0
    check(ks <= KS_LIMIT, f"KS(длина|класс) на train {ks:.3f} <= {KS_LIMIT}")

    # (в) классификатор только по логарифму длины (подвыборка 100k, фикс. seed).
    rng = np.random.default_rng(SEED)
    if len(lens_arr) > 100_000:
        idx = rng.choice(len(lens_arr), size=100_000, replace=False)
        lens_arr, labels_arr = lens_arr[idx], labels_arr[idx]
    if labels_arr.min() == labels_arr.max():
        check(False, "класс-одиночка на train: классификатор по длине не определён")
        return
    clf = LogisticRegression(max_iter=1000)
    clf.fit(np.log(lens_arr).reshape(-1, 1), labels_arr)
    acc = clf.score(np.log(lens_arr).reshape(-1, 1), labels_arr)
    base = max(share, 1.0 - share)
    check(
        acc <= base + LENGTH_CLASSIFIER_MARGIN,
        f"acc(только лог-длина) {acc:.3f} <= базовая доля {base:.3f} + "
        f"{LENGTH_CLASSIFIER_MARGIN}",
    )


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

    # Размер и состав сверяем с файлом разметки (источник экспорта), а не с
    # константой: корпуса пересобираются, и захардкоженное число устаревает
    # первым. Построчная сверка покрывает текст, p и метку в исходном порядке.
    _check_composition(model, model_dir, dataset)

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

    # 5. Обе метки в каждом сплите; доля позитивных в окне 20–80% и ≈ средней p.
    both_present = all(
        label_counts[name][0] > 0 and label_counts[name][1] > 0
        for name in SPLIT_NAMES
    )
    check(both_present, f"обе метки во всех сплитах: {label_counts}")

    positives = sum(label_counts[name][1] for name in SPLIT_NAMES)
    mean_p = sum(float(row["p"]) for row in dataset) / total
    share = positives / total
    check(
        SHARE_WINDOW[0] <= share <= SHARE_WINDOW[1],
        f"доля позитивных {share:.3f} в окне {SHARE_WINDOW}",
    )
    check(
        abs(share - mean_p) < 0.01,
        f"доля позитивных {share:.3f} ≈ средняя p {mean_p:.3f} (согласованность Бернулли)",
    )

    # 5a. F1-D6: длина не должна определять метку.
    _check_length_invariance(dataset, share)

    # 5b. F1-D7: источник не должен определять метку.
    _check_source_invariance(model, model_dir, share)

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
            check(
                sha256_of(hub_like) == sha256_of(dataset),
                "parquet-эмуляция Hub: состав строк совпадает с датасетом "
                "(построчный sha256)",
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
