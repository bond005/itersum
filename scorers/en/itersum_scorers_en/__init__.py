"""itersum-scorers-en: distilling the spaCy quality scorer for English text.

One student per language (F1-D3): the probability that a text is acceptable to
a native speaker — the calibrated probability of the positive class
``acceptable`` (index 1; ``unacceptable`` is index 0, the ClassLabel order of
the ``bond005/accept`` dataset).

Deployment contract (F1-D4-R1): the backend passes the candidate text to the
student **as a whole** — ``Scorer.score`` takes one text (a sentence or a
whole multi-sentence summary; the student is trained on both, F1-D8) and
returns the calibrated P(acceptable). The student has no sentence-splitting
layer: the CNN mean-reduces over all tokens, with no truncation (F1-D9).
Calibration is the isotonic mapping ``calibration.json`` (``kind =
"isotonic"``, thresholds ``x``/``y``) applied by linear interpolation;
``metadata.json`` carries versions, seeds, hashes and provenance (F1-D9).
The code is identical to the ``itersum_scorers_ru`` twin — the wheels are
standalone by design (F1-D9).
"""

from __future__ import annotations

import json
from bisect import bisect_right
from pathlib import Path
from typing import Any

_POSITIVE = "acceptable"


def _validate_calibration(calibration: dict[str, Any]) -> tuple[list[float], list[float]]:
    if calibration.get("kind") != "isotonic":
        raise ValueError(f"calibration kind must be 'isotonic', got {calibration.get('kind')!r}")
    xs = calibration.get("x")
    ys = calibration.get("y")
    if not isinstance(xs, list) or not isinstance(ys, list):
        raise ValueError("calibration must carry lists 'x' and 'y'")
    if not xs or len(xs) != len(ys):
        raise ValueError("calibration 'x' and 'y' must be non-empty lists of equal length")
    try:
        x_values = [float(value) for value in xs]
        y_values = [float(value) for value in ys]
    except (TypeError, ValueError) as exc:
        raise ValueError("calibration 'x' and 'y' must contain numbers") from exc
    if any(not 0.0 <= value <= 1.0 for value in y_values):
        raise ValueError("calibration 'y' must stay within [0, 1]")
    if any(right < left for left, right in zip(x_values, x_values[1:], strict=False)):
        raise ValueError("calibration 'x' must be non-decreasing")
    return x_values, y_values


def apply_calibration(calibration: dict[str, Any], scores: list[float]) -> list[float]:
    """Apply the isotonic calibration to the student's raw scores.

    Linear-interpolation semantics (np.interp): values outside the threshold
    range map to the edge ``y`` values. Pure Python, no numpy — the runtime
    wheels carry no extra dependencies.
    """
    xs, ys = _validate_calibration(calibration)
    result: list[float] = []
    for score in scores:
        if score <= xs[0]:
            result.append(ys[0])
        elif score >= xs[-1]:
            result.append(ys[-1])
        else:
            index = bisect_right(xs, score) - 1
            fraction = (score - xs[index]) / (xs[index + 1] - xs[index])
            result.append(ys[index] + fraction * (ys[index + 1] - ys[index]))
    return result


class Scorer:
    """The quality student: a spaCy pipeline + calibration + metadata."""

    def __init__(
        self,
        nlp: Any,
        calibration: dict[str, Any],
        metadata: dict[str, Any],
    ) -> None:
        self.nlp = nlp
        self.calibration = calibration
        self.metadata = metadata
        # Scoring needs only the tokenizer + textcat: the heavy base components
        # (tagger/parser/ner/lemmatizer) are disabled at inference — their
        # outputs are unused (F1-D4-R1: the text is scored whole).
        self._disabled = [name for name in nlp.pipe_names if name != "textcat"]
        _validate_calibration(calibration)  # fail at load time, not at first scoring

    def score(self, text: str) -> float:
        """The calibrated P(acceptable) of a whole candidate text (F1-D4-R1)."""
        doc = self.nlp(text, disable=self._disabled)
        raw = float(doc.cats[_POSITIVE])
        return apply_calibration(self.calibration, [raw])[0]

    def scores(self, texts: list[str]) -> list[float]:
        """Calibrated probabilities for a list of texts (each scored whole)."""
        docs = self.nlp.pipe(texts, disable=self._disabled)
        raw = [float(doc.cats[_POSITIVE]) for doc in docs]
        return apply_calibration(self.calibration, raw)


# Heavy base components that are not loaded at all (spaCy docs: `exclude`
# skips the component and its data on disk; scoring needs only the tokenizer
# + textcat, F1-D4-R1). Names absent from the pipeline are ignored.
_HEAVY_COMPONENTS = (
    "tok2vec",
    "tagger",
    "parser",
    "morphologizer",
    "attribute_ruler",
    "lemmatizer",
    "ner",
    "senter",
    "sentencizer",
)


def load(data_dir: Path | None = None) -> Scorer:
    """Load the student from the wheel data (model/, calibration.json, metadata.json).

    ``data_dir`` is a testing seam / custom layout; by default it is the
    ``data/`` directory next to the package. The heavy base components are
    excluded at load time (`exclude`), not disabled per run.
    """
    import spacy  # the wheel's only dependency (see the package pyproject)

    directory = data_dir or Path(__file__).parent / "data"
    nlp = spacy.load(str(directory / "model"), exclude=list(_HEAVY_COMPONENTS))
    calibration = json.loads((directory / "calibration.json").read_text(encoding="utf-8"))
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    return Scorer(nlp, calibration, metadata)
