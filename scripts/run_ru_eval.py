"""E7: run the RU evaluation track through the paired harness (E1).

Читает манифест RU-корпуса, выполняет самотест непустых совпадений ROUGE и
прогоняет обе ветки E1 по юридическим документам (текст + итоговый эталон).
Выборка Gazeta подключается файлами ``--gazeta-docs`` (JSONL id/text/reference).

Usage:
    python scripts/run_ru_eval.py --manifest data/ru_corpus_manifest.json \\
        --config config.json --output-dir reports/ru \\
        [--gazeta-docs data/gazeta-sample.jsonl]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import asdict
from pathlib import Path

from itersum.config import SummarizerConfig
from itersum.evaluation.paired import PairedDocument, compute_deltas, run_paired
from itersum.evaluation.ru_corpus import (
    load_fiction_manifest,
    load_ru_manifest,
    rouge_nonempty_selfcheck,
)
from itersum.infra.tokens import TokenCounter


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        default=None,
        help="RU corpus manifest JSON (legal sub-corpus; optional with --fiction-manifest)",
    )
    parser.add_argument(
        "--fiction-manifest",
        default=None,
        help="fiction sub-corpus manifest JSON (E7-D3: texts + Wikipedia plot references)",
    )
    parser.add_argument("--config", required=True, help="SummarizerConfig JSON (to_json format)")
    parser.add_argument("--output-dir", required=True, help="directory for the artifacts")
    parser.add_argument("--gazeta-docs", default=None, help="JSONL of Gazeta sample documents")
    parser.add_argument("--cache-dir", default=None, help="evaluation cache directory")
    args = parser.parse_args()

    if args.manifest is None and args.fiction_manifest is None:
        parser.error("at least one of --manifest / --fiction-manifest is required")

    counter = TokenCounter(model_name="gpt-4o-mini")
    selfcheck = rouge_nonempty_selfcheck(cache_dir=args.cache_dir)
    if selfcheck < 0.999:
        raise SystemExit(
            f"ROUGE self-check failed: rouge-1 F1 on the identical RU pair is {selfcheck:.4f}; "
            "the Cyrillic preprocessing is broken — fix it before the run (E7-D5)"
        )

    documents: list[PairedDocument] = []
    seen_ids: set[str] = set()

    def add_document(document_id: str, text: str, reference: str) -> None:
        if document_id in seen_ids:
            raise SystemExit(f"duplicate document id across sub-corpora: {document_id!r}")
        seen_ids.add(document_id)
        documents.append(PairedDocument(id=document_id, text=text, reference=reference))

    if args.manifest:
        manifest = load_ru_manifest(args.manifest, counter=counter)
        for document in manifest.legal:
            add_document(
                document.id,
                Path(document.path).read_text(encoding="utf-8"),
                Path(document.reference_path).read_text(encoding="utf-8"),
            )
    if args.fiction_manifest:
        fiction = load_fiction_manifest(args.fiction_manifest, counter=counter)
        for fiction_document in fiction.documents:
            add_document(
                fiction_document.id,
                Path(fiction_document.path).read_text(encoding="utf-8"),
                Path(fiction_document.reference_path).read_text(encoding="utf-8"),
            )
    if args.gazeta_docs:
        for line in Path(args.gazeta_docs).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            data = json.loads(line)
            add_document(
                str(data["id"]),
                str(data["text"]),
                # эталон Gazeta — редакторский реферат датасета (поле summary,
                # решение E7-D1 от 24.12.2026); поле reference допустимо как
                # переопределение
                str(data.get("reference", data.get("summary", ""))),
            )

    config = SummarizerConfig.from_json(json.loads(Path(args.config).read_text()))
    rows = asyncio.run(run_paired(documents, config))
    report = compute_deltas(rows, documents, lang="ru", cache_dir=args.cache_dir)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "ru_results.jsonl").write_text(
        "\n".join(json.dumps(asdict(row), ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    (output_dir / "ru_deltas.json").write_text(
        json.dumps(
            {"by_id": report.by_id, "excluded": list(report.excluded_ids)},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"documents: {len(documents)}, comparable: {len(report.by_id)}, "
        f"excluded: {list(report.excluded_ids)}"
    )
    print(f"artifacts: {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
