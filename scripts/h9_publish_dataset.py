#!/usr/bin/env python3
"""H9-D5: публикация датасета bertscore-text-pairs на Hugging Face.

По умолчанию — приватный репозиторий (первый шаг H9-D5); ``--public``
переключает доступ после разрешения владельца. ``--dry-run`` только печатает
список файлов. Проверка целостности — scripts/h9_validate_dataset.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", default="data/h9-dataset/bertscore-text-pairs"
    )
    parser.add_argument("--repo", default="bond005/bertscore-text-pairs")
    parser.add_argument("--private", action="store_true", default=True)
    parser.add_argument("--public", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset)
    files = sorted(path for path in dataset_dir.rglob("*") if path.is_file())
    print(f"files to upload ({len(files)}):")
    for path in files:
        print(f"  {path.relative_to(dataset_dir)}")
    if args.dry_run:
        return

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(args.repo, repo_type="dataset", private=not args.public, exist_ok=True)
    api.upload_folder(
        folder_path=str(dataset_dir),
        repo_id=args.repo,
        repo_type="dataset",
        commit_message="bertscore-text-pairs: H9 release (license-clean)",
    )
    print(f"uploaded to https://huggingface.co/datasets/{args.repo} "
          f"({'private' if not args.public else 'public'})")


if __name__ == "__main__":
    main()
