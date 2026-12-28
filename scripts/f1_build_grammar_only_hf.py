"""F1-D20: assemble the grammar-only accept dataset (row-level relabel).

The current published revision (rows, sources, provenance, hash-based splits)
is kept as is; only the target changes: p := grammar score, Bernoulli labels
redrawn from the new p (seed 42). Summary rows take their scores from the
grammar-only pool relabels (`f1_relabel_summaries_grammar.py` outputs);
sentence-source rows take the stored `p_grammar` from the full labeling files
(`f1_label_grammar_only.py` join). Emits the audit-trail records JSONL and a
save_to_disk DatasetDict per language, ready for `f1_verify_dataset.py` and
the Hub push.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scorers"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from train.label import build_grammar_only_records  # noqa: E402


def load_jsonl(path: Path) -> list[dict[str, object]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_map(path: Path, column: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for row in load_jsonl(path):
        if column in row:
            out.setdefault(str(row["text"]), float(row[column]))
    return out


def build_language(
    language: str,
    records_path: Path,
    pools_dir: Path,
    components_path: Path,
    seed: int,
    out_records: Path,
    out_hf: Path,
    labels_from_records: bool = False,
    extra_records: list[Path] | None = None,
) -> dict[str, int]:
    import datasets
    from train.split import split_records

    records = load_jsonl(records_path)
    if labels_from_records:
        # Записи уже несут финальные p/label (прошли сборку и подрезку бинов);
        # перерисовывать бернулли-метки нельзя — RNG-поток сместился бы.
        for row in records:
            if not 0.0 <= float(row["p"]) <= 1.0 or int(row["label"]) not in (0, 1):
                raise ValueError(f"bad record: {row['text'][:60]!r}")
        out_rows = records
        if extra_records:
            base_texts = {str(row["text"]) for row in out_rows}
            seen_extra: set[str] = set()
            dropped_duplicate = 0
            appended: list[dict[str, object]] = []
            for extra_path in extra_records:
                for row in load_jsonl(extra_path):
                    text = str(row["text"])
                    if not 0.0 <= float(row["p"]) <= 1.0 or int(row["label"]) not in (0, 1):
                        raise ValueError(
                            f"bad extra record in {extra_path.name}: {row['text'][:60]!r}"
                        )
                    if text in base_texts or text in seen_extra:
                        # корпус уже содержит этот текст — добавление создало бы
                        # дубликат (инвариант верификатора); первый встреченный
                        # остаётся в составе
                        dropped_duplicate += 1
                        continue
                    seen_extra.add(text)
                    appended.append(row)
            print(
                f"extra records: appended {len(appended)}, "
                f"dropped {dropped_duplicate} corpus duplicates",
                flush=True,
            )
            out_rows = out_rows + appended
            # новым строкам без сплита — тот же хэш-механизм, что и датасету
            unassigned = [row for row in out_rows if not row.get("split")]
            splits = split_records(
                [{"text": row["text"]} for row in unassigned],
                seed,
                text_of=lambda row: str(row["text"]),
            )
            by_text = {
                str(row["text"]): name
                for name, group in (
                    ("train", splits.train),
                    ("validation", splits.calibration),
                    ("test", splits.acceptance),
                )
                for row in group
            }
            for row in out_rows:
                if not row.get("split"):
                    row["split"] = by_text.get(str(row["text"]), "train")
    else:
        pool_dir = pools_dir / language / "grammar_only"
        pool_map: dict[str, float] = {}
        for pool_path in sorted(pool_dir.glob("*.grammar.jsonl")):
            for text, score in load_map(pool_path, "p_grammar").items():
                pool_map.setdefault(text, score)
        sentence_components = load_map(components_path, "p_grammar")

        summary_rows = [row for row in records if row.get("source") == "summaries"]
        sentence_rows = [row for row in records if row.get("source") != "summaries"]

        # F1-D20: p — детерминированная функция текста, поэтому любое вхождение
        # текста в пулах даёт тот же скор; конфликтов значений быть не может.
        summaries_out = build_grammar_only_records(summary_rows, pool_map, seed=seed)
        sentences_out = build_grammar_only_records(
            sentence_rows, sentence_components, seed=seed
        )
        out_rows = summaries_out + sentences_out

    out_records.parent.mkdir(parents=True, exist_ok=True)
    with out_records.open("w", encoding="utf-8") as handle:
        for row in out_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    labels = datasets.ClassLabel(names=["unacceptable", "acceptable"])
    features = datasets.Features(
        {"text": datasets.Value("string"), "p": datasets.Value("float32"), "label": labels}
    )
    splits: dict[str, datasets.Dataset] = {}
    for split in ("train", "validation", "test"):
        rows = [row for row in out_rows if row.get("split") == split]
        splits[split] = datasets.Dataset.from_list(
            [
                {"text": row["text"], "p": float(row["p"]), "label": int(row["label"])}
                for row in rows
            ],
            features=features,
        )
    dataset_dict = datasets.DatasetDict(splits)
    out_hf.mkdir(parents=True, exist_ok=True)
    dataset_dict.save_to_disk(str(out_hf))
    return {split: len(dataset) for split, dataset in dataset_dict.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", required=True, choices=["ru", "en"])
    parser.add_argument("--records", required=True, type=Path)
    parser.add_argument("--pools-dir", required=True, type=Path)
    parser.add_argument("--components", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-records", required=True, type=Path)
    parser.add_argument("--out-hf", required=True, type=Path)
    parser.add_argument(
        "--labels-from-records",
        action="store_true",
        help="records already carry final p/label (post-trim rebuild) — do not redraw",
    )
    parser.add_argument(
        "--extra-records",
        nargs="*",
        default=[],
        type=Path,
        help="JSONL files with final rows appended as-is (e.g. the RuCoLA pool)",
    )
    args = parser.parse_args()

    counts = build_language(
        args.language,
        args.records,
        args.pools_dir,
        args.components,
        args.seed,
        args.out_records,
        args.out_hf,
        labels_from_records=args.labels_from_records,
        extra_records=args.extra_records,
    )
    print(f"{args.language}: grammar-only dataset assembled: {counts}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
