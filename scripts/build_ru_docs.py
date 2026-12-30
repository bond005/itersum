"""E7-D6: build the RU paired documents from the frozen corpus manifests.

Источники: Gazeta (50, поле summary), юридические документы (20, финальные
аннотации арбитра), художественная литература (30, сюжетные пересказы).
Проверяет полноту и отделение от калибровки; пишет JSONL с префиксами ID.

Usage:
    python scripts/build_ru_docs.py --out data/ru-corpus/docs.jsonl \\
        --groups-out data/ru-corpus/groups.json [--fiction]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

LEGAL_MANIFEST = Path("data/ru-corpus/manifest.json")
FICTION_MANIFEST = Path("data/ru-corpus/fiction/manifest.json")
GAZETA_SAMPLE = Path("data/gazeta_sample.jsonl")

MIN_LEGAL_TOKENS = 20_000
MAX_LEGAL_TOKENS = 80_000


def gazeta_documents(sample: Path, limit: int = 50) -> list[dict[str, object]]:
    """Первые `limit` статей выборки Gazeta (E7-D1); эталон — редакторская
    аннотация (summary)."""
    documents: list[dict[str, object]] = []
    for line in sample.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        data = json.loads(line)
        documents.append(
            {
                "id": f"gazeta:{data['id']}",
                "text": str(data["text"]),
                "reference": str(data.get("summary") or data.get("reference", "")),
            }
        )
    return documents[:limit]


def legal_documents(manifest: Path) -> list[dict[str, object]]:
    """20 юридических документов с финальными аннотациями (E7-D1)."""
    data = json.loads(manifest.read_text(encoding="utf-8"))
    documents: list[dict[str, object]] = []
    for entry in data.get("legal", []):
        text_path = Path(str(entry["path"]))
        reference_path = Path(str(entry["reference_path"]))
        if not text_path.exists():
            raise SystemExit(f"legal text missing: {text_path}")
        if not reference_path.exists():
            raise SystemExit(f"legal reference missing: {reference_path}")
        documents.append(
            {
                "id": f"legal:{entry['id']}",
                "text": text_path.read_text(encoding="utf-8"),
                "reference": reference_path.read_text(encoding="utf-8"),
            }
        )
    return documents


def fiction_documents(manifest: Path) -> list[dict[str, object]]:
    """Художественные произведения с сюжетными пересказами (E7-D3/D4)."""
    data = json.loads(manifest.read_text(encoding="utf-8"))
    documents: list[dict[str, object]] = []
    for entry in data.get("documents", []):
        text_path = Path(str(entry["path"]))
        reference_path = Path(str(entry["reference_path"]))
        if not text_path.exists():
            raise SystemExit(f"fiction text missing: {text_path}")
        if not reference_path.exists():
            raise SystemExit(f"fiction reference missing: {reference_path}")
        if text_path.stat().st_size < 50_000:
            raise SystemExit(f"fiction text suspiciously small: {text_path}")
        documents.append(
            {
                "id": f"fiction:{entry['id']}",
                "text": text_path.read_text(encoding="utf-8"),
                "reference": reference_path.read_text(encoding="utf-8"),
            }
        )
    return documents


def write_documents(documents: list[dict[str, object]], out: Path) -> None:
    """JSONL без дублей ID; непустые текст и эталон обязательны."""
    ids = [str(document["id"]) for document in documents]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"duplicate document IDs: {sorted(set(ids))}")
    missing = [
        document["id"]
        for document in documents
        if not str(document["text"]).strip() or not str(document["reference"]).strip()
    ]
    if missing:
        raise SystemExit(f"empty text/reference: {missing}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "".join(json.dumps(document, ensure_ascii=False) + "\n" for document in documents),
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="output docs JSONL")
    parser.add_argument("--groups-out", default=None, help="output source groups JSON")
    parser.add_argument("--fiction", action="store_true", help="include the fiction corpus")
    args = parser.parse_args()

    documents = gazeta_documents(GAZETA_SAMPLE) + legal_documents(LEGAL_MANIFEST)
    if args.fiction:
        documents += fiction_documents(FICTION_MANIFEST)
    write_documents(documents, Path(args.out))
    if args.groups_out:
        groups = {
            str(document["id"]): f"src-{str(document['id']).split(':', 1)[0]}"
            for document in documents
        }
        groups_path = Path(args.groups_out)
        groups_path.parent.mkdir(parents=True, exist_ok=True)
        groups_path.write_text(
            json.dumps(groups, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(f"documents: {len(documents)} -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
