"""A3 smoke tests: the package imports offline and loads no heavy extras.

These tests verify the packaging acceptance criteria: a base install works
without network, without model weights and without the scoring extras.
"""

import subprocess
import sys
import tomllib
from pathlib import Path

import itersum

ROOT = Path(__file__).resolve().parents[1]


def test_package_imports_and_version_matches_pyproject() -> None:
    with (ROOT / "pyproject.toml").open("rb") as handle:
        declared = tomllib.load(handle)["project"]["version"]
    assert itersum.__version__ == declared


def test_base_import_loads_no_scoring_extras() -> None:
    # Run in a subprocess so the check stays valid in a session where other
    # tests loaded torch or transformers (B5: scoring models stay unloaded).
    code = (
        "import sys, itersum;"
        "assert 'torch' not in sys.modules, 'torch was loaded';"
        "assert 'transformers' not in sys.modules, 'transformers was loaded';"
        "print(itersum.__version__)"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT)
