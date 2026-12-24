#!/usr/bin/env python3
"""E6: конвертация сырого longbook_sum_eng.jsonl в parquet для локальной задачи.

Сырой jsonl (коммит 90f03943..., sha256 в meta.json) pyarrow-парсер JSON не
читает: документы по ~1.7М символов превышают лимит парсера. Parquet
ограничений на размер поля не имеет, поэтому задача E6 грузит parquet.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

DATA = Path(__file__).resolve().parents[1] / "data" / "ladder-data" / "infinitebench"
SOURCE = DATA / "longbook_sum_eng.jsonl"
TARGET = DATA / "longbook_sum_eng.parquet"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    rows = []
    with SOURCE.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, TARGET)
    print(f"rows: {len(rows)}")
    print(f"parquet: {TARGET} ({TARGET.stat().st_size} bytes)")
    print("parquet sha256:", sha256_of(TARGET))
    return 0


if __name__ == "__main__":
    sys.exit(main())
