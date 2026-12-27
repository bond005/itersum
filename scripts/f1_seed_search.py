"""F1-D15: подбор проходящего ``--balance-seed`` для сборки датасета.

Гейты верификатора (доля позитивных по бинам длины и источникам) зависят от
детерминированного сэмпла, поэтому для нового состава пулов seed подбирается
перебором: для каждого кандидата запускается сборка (f1_make_dataset.py) и
верификатор (f1_verify_dataset.py); первый прошедший seed фиксируется в
отчёте. Публикация (--push) выполняется отдельной командой после явной
проверки победившей сборки.

Usage:
    python scripts/f1_seed_search.py --model ru \
        --sentence-labels data/f1-corpora/ru/ru.balanced.labels.jsonl \
        --summary-labels data/f1-corpora/ru/ru.summary_labels_meno_tiny.jsonl \
            data/f1-corpora/ru/ru.summary_labels_meno_tiny.b512.jsonl \
        --summary-weights 1.0,1.0 \
        --sentence-ratio 0.5 \
        --seeds 20261231,20261232,20261233 \
        --out-dir data/f1-corpora/hf/accept-search
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent


def build_command(args: argparse.Namespace, seed: int) -> list[str]:
    command = [
        sys.executable,
        str(SCRIPTS / "f1_make_dataset.py"),
        "--model",
        args.model,
        "--sentence-labels",
        str(args.sentence_labels),
        "--summary-labels",
        *(str(path) for path in args.summary_labels),
        "--sentence-ratio",
        str(args.sentence_ratio),
        "--balance-shares",
        "--balance-seed",
        str(seed),
        "--out-dir",
        str(args.out_dir),
        "--seed",
        str(args.seed),
    ]
    if args.summary_weights:
        command += ["--summary-weights", args.summary_weights]
    if args.write_card:
        command.append("--write-card")
    return command


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="ru | en")
    parser.add_argument("--sentence-labels", required=True, type=Path)
    parser.add_argument("--summary-labels", nargs="+", required=True, type=Path)
    parser.add_argument("--summary-weights", default="")
    parser.add_argument("--sentence-ratio", type=float, default=0.5)
    parser.add_argument(
        "--seeds",
        default="20261231",
        help="кандидаты через запятую, проверяются по порядку",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/f1-corpora/hf/accept-search"))
    parser.add_argument("--seed", type=int, default=42, help="seed сплит-хэша сборщика")
    parser.add_argument("--write-card", action="store_true")
    args = parser.parse_args()

    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    for seed in seeds:
        print(f"=== seed {seed}: сборка…", flush=True)
        build = subprocess.run(build_command(args, seed), capture_output=True, text=True)
        if build.returncode != 0:
            print(
                f"--- seed {seed}: сборка упала\n{build.stdout[-2000:]}\n{build.stderr[-2000:]}",
                flush=True,
            )
            continue
        print(f"=== seed {seed}: верификация…", flush=True)
        verify = subprocess.run(
            [
                sys.executable,
                str(SCRIPTS / "f1_verify_dataset.py"),
                "--data-dir",
                str(args.out_dir),
                "--model",
                args.model,
            ],
            capture_output=True,
            text=True,
        )
        tail = "\n".join((verify.stdout + verify.stderr).splitlines()[-15:])
        if verify.returncode == 0:
            print(f"WINNER seed {seed} (датасет в {args.out_dir})", flush=True)
            return 0
        print(f"--- seed {seed}: верификатор не прошёл; хвост вывода:\n{tail}", flush=True)
    print(f"ни один seed из {seeds} не прошёл — расширить список или править смесь", flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
