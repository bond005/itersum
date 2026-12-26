"""itersum-scorers-ru: дистиллированный spaCy-скоринг качества русского текста.

Один студент на язык (F1-D3): вероятность «текст приемлем для носителя» —
калиброванная вероятность позитивного класса ``acceptable`` (индекс 1;
``unacceptable`` — индекс 0, порядок ClassLabel датасета ``bond005/accept``).

Контракт применения (F1-D4-R1): бэкенд передаёт студенту текст кандидата
**целиком** — ``Scorer.score`` принимает один текст (предложение или целое
многосоставное саммари; студент обучен и на том, и на другом — F1-D8) и
возвращает калиброванную P(acceptable). Слоя разбиения на предложения у
студента нет: CNN усредняет признаки по всем токенам, обрезки нет (F1-D9).
Калибровка — изотоническое отображение ``calibration.json``
(``kind = "isotonic"``, пороги ``x``/``y``), применяемое линейной
интерполяцией; ``metadata.json`` несёт версии, seed, хэши и провенанс
(F1-D9). Код идентичен близнецу ``itersum_scorers_en`` — колёса автономны
по замыслу (F1-D9).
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
    """Применить изотоническую калибровку к сырым скорам студента.

    Семантика линейной интерполяции (np.interp): значения вне диапазона порогов
    отображаются в крайние ``y``. Чистая функция без numpy — рантайм колёс не
    тянет лишних зависимостей.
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
    """Студент качества: spaCy-пайплайн + калибровка + метаданные."""

    def __init__(
        self,
        nlp: Any,
        calibration: dict[str, Any],
        metadata: dict[str, Any],
    ) -> None:
        self.nlp = nlp
        self.calibration = calibration
        self.metadata = metadata
        # Скорингу нужен только токенизатор + textcat: тяжёлые компоненты базы
        # (tagger/parser/ner/лемматизатор) отключаются при инференсе — их
        # выходы не используются (F1-D4-R1: текст скорится целиком).
        self._disabled = [name for name in nlp.pipe_names if name != "textcat"]
        _validate_calibration(calibration)  # падать на загрузке, а не на первом скоринге

    def score(self, text: str) -> float:
        """Калиброванная P(acceptable) целого текста-кандидата (F1-D4-R1)."""
        doc = self.nlp(text, disable=self._disabled)
        raw = float(doc.cats[_POSITIVE])
        return apply_calibration(self.calibration, [raw])[0]

    def scores(self, texts: list[str]) -> list[float]:
        """Калиброванные вероятности для списка текстов (каждый — целиком)."""
        docs = self.nlp.pipe(texts, disable=self._disabled)
        raw = [float(doc.cats[_POSITIVE]) for doc in docs]
        return apply_calibration(self.calibration, raw)


# Тяжёлые компоненты базы, которые не загружаются вовсе (docs spaCy:
# «exclude» — компонент и его данные не читаются с диска; для скоринга нужен
# только токенизатор + textcat, F1-D4-R1). Отсутствующие имена игнорируются.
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
    """Загрузить студента из данных колеса (model/, calibration.json, metadata.json).

    ``data_dir`` — тестовый шов / нестандартная раскладка; по умолчанию —
    ``data/`` рядом с пакетом. Тяжёлые компоненты базы исключаются при
    загрузке (``exclude``), а не отключаются на прогоне.
    """
    import spacy  # единственная зависимость колеса (см. pyproject пакета)

    directory = data_dir or Path(__file__).parent / "data"
    nlp = spacy.load(str(directory / "model"), exclude=list(_HEAVY_COMPONENTS))
    calibration = json.loads((directory / "calibration.json").read_text(encoding="utf-8"))
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    return Scorer(nlp, calibration, metadata)
