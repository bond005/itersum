"""E8-D2 tests: the standalone RadGraph scorer's input handling."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

scripts_dir = Path(__file__).resolve().parents[2] / "scripts"
spec = importlib.util.spec_from_file_location("score_radgraph", scripts_dir / "score_radgraph.py")
assert spec and spec.loader
module = importlib.util.module_from_spec(spec)
sys.modules["score_radgraph"] = module
spec.loader.exec_module(module)


def test_load_pairs_from_samples(tmp_path: Path) -> None:
    samples = tmp_path / "samples.json"
    samples.write_text(
        json.dumps(
            {
                "mimic_repsum_local": [
                    {
                        "doc_id": 0,
                        "target": ["IMPRESSION: target"],
                        "resps": [["prediction text"]],
                    },
                    {"doc_id": 1, "target": "IMPRESSION: short", "resps": [[]]},
                ]
            }
        ),
        encoding="utf-8",
    )
    pairs = module.load_pairs(samples)
    assert pairs == [("prediction text", "IMPRESSION: target")]


def test_score_radgraph_empty_is_nan() -> None:
    mean, counted = module.score_radgraph([])
    assert mean != mean  # NaN
    assert counted == 0


def test_main_writes_radgraph_json(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    samples = tmp_path / "samples.json"
    samples.write_text(
        json.dumps(
            {
                "mimic_repsum_local": [
                    {"doc_id": 0, "target": ["IMPRESSION: target"], "resps": [["pred"]]}
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(module, "score_radgraph", lambda pairs: (0.42, 1))
    out = tmp_path / "radgraph.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["score_radgraph", "--samples", str(samples), "--out", str(out)],
    )
    assert module.main() == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload == {"f1_radgraph": 0.42, "scored_pairs": 1, "total_pairs": 1}


def test_load_pairs_jsonl(tmp_path: Path) -> None:
    pairs_path = tmp_path / "pairs.jsonl"
    pairs_path.write_text(
        "".join(json.dumps({"prediction": f"p{i}", "reference": f"r{i}"}) + "\n" for i in range(2)),
        encoding="utf-8",
    )
    assert module.load_pairs_jsonl(pairs_path) == [("p0", "r0"), ("p1", "r1")]
    empty = tmp_path / "empty.jsonl"
    empty.write_text('{"prediction": "", "reference": "r"}\n', encoding="utf-8")
    assert module.load_pairs_jsonl(empty) == []
