#!/usr/bin/env python3
"""H9-D4: build the candidate pairs for the sealed holdout.

Читает data/h9-holdout/holdout.jsonl (запечатанные D и R) и строит те же 11
детерминированных кандидатов, что и в выборке. Пары нужны только на этапе
оценки — после фиксации слоя; тексты остаются вне Git.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from itersum.evaluation.h9_pairs import build_candidates


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout", default="data/h9-holdout/holdout.jsonl")
    parser.add_argument("--output", default="data/h9-holdout/pairs.jsonl")
    args = parser.parse_args()

    documents = [
        json.loads(line)
        for line in Path(args.holdout).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    pairs = []
    for position, doc in enumerate(documents):
        other_reference = documents[(position + 1) % len(documents)]["reference"]
        pairs.extend(
            build_candidates(
                doc["doc_id"],
                doc["document"],
                doc["reference"],
                doc["lang"],
                other_reference=other_reference,
            )
        )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in pairs:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(pairs)} holdout pairs to {output}")


if __name__ == "__main__":
    main()
