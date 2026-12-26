"""F1-D6: сбалансировать размеченный корпус по длине перед экспортом.

Читает корпус и файл разметки (записи выровнены 1:1), отбрасывает строки
длиннее `--max-words`, внутри каждого бина длины триммит мажоритарный класс
до полосы [share−0.05, share+0.05] вокруг глобальной доли, и пишет
сбалансированные файлы `{model}.balanced.jsonl` и
`{model}.balanced.labels.jsonl` плюс сводку в stdout.

Использование:
    python scripts/f1_balance_length.py --model ru \\
        --corpus data/f1-corpora/ru/ru.jsonl \\
        --labels data/f1-corpora/ru/ru.labels.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scorers"))

from train.balance import balance_rows  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="ru | en (имя выходных файлов)")
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--max-words", type=int, default=60)
    args = parser.parse_args()

    corpus = [
        json.loads(line)
        for line in args.corpus.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    labels = [
        json.loads(line)
        for line in args.labels.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(corpus) != len(labels):
        print(
            f"корпус ({len(corpus)}) и разметка ({len(labels)}) не выровнены 1:1",
            file=sys.stderr,
        )
        return 1

    rows = []
    for corpus_row, label_row in zip(corpus, labels, strict=True):
        if corpus_row["text"] != label_row["text"]:
            print("тексты корпуса и разметки разошлись", file=sys.stderr)
            return 1
        rows.append(
            {
                "corpus": corpus_row,
                "labels": label_row,
                "text": corpus_row["text"],
                "label": label_row["label"],
            }
        )
    # F1-D7: синтетические пары защищены от тримминга по длине — их доля
    # задана построением (минимальные пары), тримминг портит баланс блока.
    protected = [row["corpus"].get("source") == "synthetic" for row in rows]

    kept, report = balance_rows(rows, max_words=args.max_words, protected=protected)
    print(f"model={args.model}")
    print(f"  cap {args.max_words} слов: выброшено {report['capped_rows']}")
    print(f"  защищённых (синтетика): {report['protected_rows']}")
    print(f"  до:   {report['before']['rows']} строк, доля {report['before']['share']:.3f}")
    print(f"  после: {report['after']['rows']} строк, доля {report['after']['share']:.3f}")
    before_bins = report["first_pass"]["bins"]
    after_bins = report["last_pass"]["bins"]
    for bin_name, entry in after_bins.items():
        before_entry = before_bins[bin_name]
        if entry.get("dropped"):
            print(
                f"  бин {bin_name}: размер {entry['size']}, "
                f"доля до {before_entry['share_before']:.3f} — выброшен"
            )
        else:
            print(
                f"  бин {bin_name}: {before_entry['size']} -> {entry['kept']} строк, "
                f"доля {before_entry['share_before']:.3f} -> {entry['share_after']:.3f}"
            )

    out_corpus = args.corpus.with_name(f"{args.model}.balanced.jsonl")
    out_labels = args.labels.with_name(f"{args.model}.balanced.labels.jsonl")
    out_corpus.write_text(
        "\n".join(json.dumps(row["corpus"], ensure_ascii=False) for row in kept) + "\n",
        encoding="utf-8",
    )
    out_labels.write_text(
        "\n".join(json.dumps(row["labels"], ensure_ascii=False) for row in kept) + "\n",
        encoding="utf-8",
    )
    print(f"записано: {out_corpus} и {out_labels}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
