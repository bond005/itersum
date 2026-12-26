"""F1-D9: build the itersum-scorers wheel from trained artifacts (CLI).

Stages model/, calibration.json and metadata.json into the package directory,
records the model-directory hash in the metadata copy and builds the wheel.

Usage:
    python scripts/f1_pack.py --language ru --model-dir artifacts/ru --out-dir artifacts/dist
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scorers"))

from train.pack import build_wheel, hash_dir  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", required=True, choices=["ru", "en"])
    parser.add_argument("--model-dir", required=True, help="trained artifacts")
    parser.add_argument("--version", default=None, help="wheel version (default: itersum's)")
    parser.add_argument("--out-dir", required=True, help="wheel output directory")
    args = parser.parse_args()
    wheel = build_wheel(
        args.language,
        args.model_dir,
        version=args.version,
        out_dir=Path(args.out_dir),
    )
    print(f"wheel: {wheel} ({wheel.stat().st_size / 1_048_576.0:.1f} MB)")
    print(f"model dir sha256: {hash_dir(Path(args.model_dir) / 'model')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
