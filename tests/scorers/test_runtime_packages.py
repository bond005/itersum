"""F1 tests: runtime packages of the distilled scorers (F1-D9, examples 7–9).

Проверяются оба пакета колёс (``itersum_scorers_ru`` / ``itersum_scorers_en``)
офлайн: калибровочная интерполяция, валидация, скоринг на фейковом spaCy и
``load()`` с подменённым модулем spaCy. Реальные пайплайны грузит
``model``-маркированный тест в venv обучения.
"""

import json
import sys
from pathlib import Path
from typing import Any

import itersum_scorers_en
import itersum_scorers_ru
import pytest

CALIBRATION = {"kind": "isotonic", "x": [0.1, 0.5, 0.9], "y": [0.0, 0.5, 1.0]}


@pytest.mark.parametrize("module", [itersum_scorers_ru, itersum_scorers_en])
def test_apply_calibration_interpolation(module: Any) -> None:
    calibrated = module.apply_calibration(CALIBRATION, [0.1, 0.5, 0.9, 0.3, 0.7, 0.0, 1.0])
    assert calibrated == pytest.approx([0.0, 0.5, 1.0, 0.25, 0.75, 0.0, 1.0])


@pytest.mark.parametrize("module", [itersum_scorers_ru, itersum_scorers_en])
def test_apply_calibration_single_threshold(module: Any) -> None:
    calibrated = module.apply_calibration(
        {"kind": "isotonic", "x": [0.5], "y": [0.3]}, [0.0, 0.5, 1.0]
    )
    assert calibrated == pytest.approx([0.3, 0.3, 0.3])


@pytest.mark.parametrize("module", [itersum_scorers_ru, itersum_scorers_en])
def test_apply_calibration_invalid(module: Any) -> None:
    with pytest.raises(ValueError, match="isotonic"):
        module.apply_calibration({"kind": "linear", "x": [0.0], "y": [0.0]}, [0.5])
    with pytest.raises(ValueError, match="equal length"):
        module.apply_calibration({"kind": "isotonic", "x": [0.0, 0.5], "y": [0.0]}, [0.5])
    with pytest.raises(ValueError, match="non-empty"):
        module.apply_calibration({"kind": "isotonic", "x": [], "y": []}, [0.5])
    with pytest.raises(ValueError, match="numbers"):
        module.apply_calibration({"kind": "isotonic", "x": ["a"], "y": [0.0]}, [0.5])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        module.apply_calibration({"kind": "isotonic", "x": [0.0], "y": [1.5]}, [0.5])
    with pytest.raises(ValueError, match="non-decreasing"):
        module.apply_calibration({"kind": "isotonic", "x": [0.9, 0.1], "y": [0.0, 1.0]}, [0.5])


class FakeDoc:
    def __init__(self, raw: float) -> None:
        self.cats = {"acceptable": raw}


class FakeNlp:
    pipe_names = ["tagger", "parser", "textcat"]

    def __init__(self, raws: dict[str, float]) -> None:
        self.raws = raws
        self.last_disable: object = None

    def __call__(self, text: str, disable: object = None) -> FakeDoc:
        self.last_disable = disable
        return FakeDoc(self.raws.get(text, 0.5))

    def pipe(self, texts: list[str], disable: object = None) -> list[FakeDoc]:
        self.last_disable = disable
        return [FakeDoc(self.raws.get(text, 0.5)) for text in texts]


@pytest.mark.parametrize("module", [itersum_scorers_ru, itersum_scorers_en])
def test_scorer_disables_heavy_components(module: Any) -> None:
    """Инференс отключает всё, кроме textcat (F1-D4-R1, throughput F2)."""
    fake = FakeNlp({"ok": 0.5})
    scorer = module.Scorer(fake, CALIBRATION, metadata={})
    scorer.score("ok")
    assert fake.last_disable == ["tagger", "parser"]
    scorer.scores(["ok"])
    assert fake.last_disable == ["tagger", "parser"]


@pytest.mark.parametrize("module", [itersum_scorers_ru, itersum_scorers_en])
def test_scorer_score(module: Any) -> None:
    scorer = module.Scorer(FakeNlp({"ok": 0.25}), CALIBRATION, metadata={})
    assert scorer.score("ok") == pytest.approx(0.1875)  # 0.25 → (0.25-0.1)/0.4*0.5
    assert scorer.score("unknown") == pytest.approx(0.5)


@pytest.mark.parametrize("module", [itersum_scorers_ru, itersum_scorers_en])
def test_scorer_scores_uses_pipe(module: Any) -> None:
    scorer = module.Scorer(FakeNlp({"a": 0.1, "b": 0.9}), CALIBRATION, metadata={})
    assert scorer.scores(["a", "b"]) == pytest.approx([0.0, 1.0])


@pytest.mark.parametrize("module", [itersum_scorers_ru, itersum_scorers_en])
def test_scorer_invalid_calibration_fails_at_construction(module: Any) -> None:
    with pytest.raises(ValueError, match="isotonic"):
        module.Scorer(FakeNlp({}), {"kind": "linear", "x": [], "y": []}, metadata={})


@pytest.mark.parametrize("module", [itersum_scorers_ru, itersum_scorers_en])
def test_load(module: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """load() читает data/ рядом с пакетом; spaCy подменён фейком."""
    loaded_paths: list[str] = []

    class FakeSpacy:
        @staticmethod
        def load(path: str, exclude: object = None) -> FakeNlp:
            loaded_paths.append(path)
            excluded.extend(exclude or [])
            return FakeNlp({"ok": 0.9})

    monkeypatch.setitem(sys.modules, "spacy", FakeSpacy)
    excluded: list[str] = []
    data_dir = tmp_path / "data"
    (data_dir / "model").mkdir(parents=True)
    (data_dir / "calibration.json").write_text(json.dumps(CALIBRATION), encoding="utf-8")
    (data_dir / "metadata.json").write_text(json.dumps({"language": "test"}), encoding="utf-8")
    scorer = module.load(data_dir=data_dir)
    assert loaded_paths == [str(data_dir / "model")]
    assert "tagger" in excluded and "parser" in excluded  # exclude, не disable
    assert scorer.metadata == {"language": "test"}
    assert scorer.score("ok") == pytest.approx(1.0)
