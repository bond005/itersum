"""F1-D9 model-marked tests: real spaCy training (the dedicated venv only).

Запускается в venv обучения (`-m model`): проверяет гейт детерминизма
F1-D9 (два прогона → побайтно одинаковые веса) и структуру пайплайна
(базовые компоненты + textcat с метками ClassLabel).
"""

import hashlib
import json
import random
from pathlib import Path

import pytest
from train.train import (
    TrainingConfig,
    records_from_splits,
    train_student,
)

pytestmark = pytest.mark.model

pytest.importorskip("spacy")


def _hash_tree(path: Path) -> str:
    digest = hashlib.sha256()
    for entry in sorted(path.rglob("*")):
        if entry.is_file():
            digest.update(str(entry.relative_to(path)).encode())
            digest.update(entry.read_bytes())
    return digest.hexdigest()


def make_records(n: int = 300) -> list[dict[str, object]]:
    import spacy

    nlp = spacy.blank("en")
    sentences = [
        "The cat sleeps on the mat.",
        "The cat sleep on the mat.",
        "A quick brown fox jumps over the lazy dog.",
        "A quick brown fox jump over the lazy dog.",
        "Scientists describe the new method in the paper.",
        "Scientists describes the new method in the paper.",
        "The weather today is cold and windy.",
        "Children plays in the park every morning.",
        "Every student reads an interesting book.",
        "Every student read an interesting book.",
    ]
    rows = []
    for i in range(n):
        text = sentences[i % len(sentences)]
        doc = nlp(text)
        words = [token.text for token in doc if token.is_alpha]
        # простой детерминированный скор от длины и формы — только для гейта
        probability = 0.4 + 0.5 * (i % 2)
        rows.append({"text": text, "p": probability, "label": i % 2, "_words": len(words)})
    train_end = int(n * 0.8)
    validation_end = train_end + int(n * 0.1)
    return records_from_splits(
        [{k: v for k, v in row.items() if k != "_words"} for row in rows[:train_end]],
        [{k: v for k, v in row.items() if k != "_words"} for row in rows[train_end:validation_end]],
        [{k: v for k, v in row.items() if k != "_words"} for row in rows[validation_end:]],
    )


def test_real_training_determinism(tmp_path: Path) -> None:
    """Два прогона с одинаковыми seed → побайтно одинаковые артефакты (F1-D9)."""
    records = make_records(300)
    config = TrainingConfig(
        language="en",
        label_seed=42,
        train_seed=20261226,
        iterations=2,
        min_batch=32,
        max_batch=64,
    )
    label_file = tmp_path / "labels.jsonl"
    label_file.write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )
    outputs = []
    for index in range(2):
        import numpy as np  # засев инициализации thinc; только в venv обучения

        random.seed(config.train_seed)
        np.random.seed(config.train_seed)
        outputs.append(
            train_student(
                records,
                config,
                tmp_path / f"run{index}",
                label_file=label_file,
            )
        )
    first = _hash_tree(outputs[0] / "model")
    second = _hash_tree(outputs[1] / "model")
    assert first == second, "real weights must be byte-identical across runs"


def test_real_pipeline_structure(tmp_path: Path) -> None:
    """Базовые компоненты на месте, textcat добавлен с метками ClassLabel."""
    import spacy
    from train.train import _build_pipeline

    nlp = _build_pipeline("en")
    assert "textcat" in nlp.pipe_names
    assert "tok2vec" in nlp.pipe_names  # база md не тронута
    labels = list(nlp.get_pipe("textcat").labels)
    assert labels == ["unacceptable", "acceptable"]
    # спайси-пайплайн сохраняется и грузится обратно
    path = tmp_path / "model"
    nlp.to_disk(path)
    loaded = spacy.load(str(path))
    assert list(loaded.get_pipe("textcat").labels) == ["unacceptable", "acceptable"]
