"""E1/E6: build the paired-document JSONL from harness samples and local JSONL.

Входы: ``samples.json`` задач lm-eval (поле ``arguments``/``target``) и/или
сырые строки датасета (``context``/``answer``). Для QMSum вопрос выделяется
``parse_qmsum_context`` и сохраняется отдельно, чтобы опорная ветка не теряла
его при усечении. Группы бутстрэпа формируются по хешу текста источника:
одинаковые документы попадают в одну единицу ресэмплинга (E6-D3).

Usage:
    python scripts/build_paired_docs.py --samples reports/ladder/gov/samples.json \\
        --jsonl data/ladder-data/infinitebench/longbook_sum_eng.jsonl \\
        --context-key context --reference-key answer --out docs.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from itersum.evaluation.lm_eval_backend import QA_TASK_PARSERS


def reference_from_target(target: object) -> str:
    """Эталон из поля ``target`` выгрузки harness: строка или первый элемент."""
    if isinstance(target, str):
        return target
    if isinstance(target, (list, tuple)) and target:
        return str(target[0])
    raise ValueError(f"empty or unexpected target: {target!r}")


def rows_from_samples(samples: Path, task: str) -> list[dict[str, object]]:
    """Строки документов из samples.json одной задачи (E1/E6)."""
    data = json.loads(samples.read_text(encoding="utf-8"))
    task_rows = data.get(task, data)
    if not isinstance(task_rows, list):
        raise ValueError(f"no sample list for task {task!r} in {samples}")
    rows: list[dict[str, object]] = []
    for index, sample in enumerate(task_rows):
        doc_id = str(sample.get("doc_id", index))
        arguments = sample.get("arguments")
        if not arguments:
            raise ValueError(f"sample {doc_id!r} has no arguments")
        context = str(arguments[0][0])
        row: dict[str, object] = {
            "id": doc_id,
            "text": context,
            "reference": reference_from_target(sample.get("target")),
        }
        parser = QA_TASK_PARSERS.get(task)
        if parser is not None:
            question, text = parser(context)
            if question is None:
                raise ValueError(f"task {task!r} sample {doc_id!r}: question not extracted")
            row["text"] = text
            row["question"] = question
        rows.append(row)
    return rows


def rows_from_jsonl(
    path: Path,
    *,
    context_key: str,
    reference_key: str,
    id_key: str | None = None,
) -> list[dict[str, object]]:
    """Строки документов из сырого JSONL датасета (E6: longbook_sum_eng)."""
    rows: list[dict[str, object]] = []
    for index, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        data = json.loads(line)
        reference = data.get(reference_key)
        if isinstance(reference, (list, tuple)):
            reference = reference[0] if reference else ""
        row: dict[str, object] = {
            "id": str(data.get(id_key, index)),
            "text": str(data.get(context_key, "")),
            "reference": str(reference),
        }
        if not row["text"] or not row["reference"]:
            raise ValueError(f"empty context/reference in {path} line {index}")
        rows.append(row)
    return rows


def source_groups(rows: list[dict[str, object]]) -> dict[str, str]:
    """Группы бутстрэпа: повторяющиеся тексты — одна единица (E6-D3)."""
    groups: dict[str, str] = {}
    for row in rows:
        digest = hashlib.sha256(str(row["text"]).encode("utf-8")).hexdigest()[:16]
        groups[str(row["id"])] = f"src-{digest}"
    return groups


def write_docs(rows: list[dict[str, object]], out: Path) -> None:
    """Записать JSONL документов; дубликаты ID — ошибка (E1-D7)."""
    ids = [str(row["id"]) for row in rows]
    if len(set(ids)) != len(ids):
        duplicates = sorted({id_ for id_ in ids if ids.count(id_) > 1})
        raise ValueError(f"duplicate document IDs: {duplicates}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--samples", action="append", default=[], help="samples.json plus task name (path:task)"
    )
    parser.add_argument("--jsonl", action="append", default=[], help="raw dataset JSONL")
    parser.add_argument("--context-key", default="context", help="JSONL context field")
    parser.add_argument("--reference-key", default="answer", help="JSONL reference field")
    parser.add_argument("--id-key", default=None, help="JSONL id field")
    parser.add_argument(
        "--id-prefix", default="", help="prefix applied to every built document ID"
    )
    parser.add_argument("--out", required=True, help="output docs JSONL")
    parser.add_argument("--groups-out", default=None, help="output source groups JSON")
    args = parser.parse_args()

    rows: list[dict[str, object]] = []
    for spec in args.samples:
        path_text, _, task = spec.partition(":")
        if not task:
            raise SystemExit("--samples expects 'path:task'")
        rows.extend(rows_from_samples(Path(path_text), task))
    for spec in args.jsonl:
        rows.extend(
            rows_from_jsonl(
                Path(spec),
                context_key=args.context_key,
                reference_key=args.reference_key,
                id_key=args.id_key,
            )
        )
    if args.id_prefix:
        for row in rows:
            row["id"] = f"{args.id_prefix}{row['id']}"
    if not rows:
        raise SystemExit("no documents built")
    write_docs(rows, Path(args.out))
    if args.groups_out:
        groups_path = Path(args.groups_out)
        groups_path.parent.mkdir(parents=True, exist_ok=True)
        groups_path.write_text(
            json.dumps(source_groups(rows), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(f"documents: {len(rows)} -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
