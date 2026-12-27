"""F1 tests: spaCy TextCatBOW training, calibration and metadata (F1 examples 7–9).

Офлайн-набор: spaCy и sklearn не импортируются — пайплайн, цикл обучения и
изотоника подменяются фейками через monkeypatch. Реальное обучение покрывает
``model``-маркированный тест (запускается в отдельном venv со spaCy 3.x).
"""

import hashlib
import json
import sys
import types
from pathlib import Path

import pytest
from train import train as train_mod
from train.train import (
    TrainingConfig,
    load_dataset_records,
    records_from_splits,
    train_student,
    validate_records,
)

from itersum.exceptions import InvalidConfigError

_RU = "ru"
_EN = "en"


def make_records(n: int, p: float = 0.5) -> list[dict[str, object]]:
    """Записи, как их вернул бы датасет: со сплитами 80/10/10 по индексу."""
    train_end = int(n * 0.8)
    validation_end = train_end + int(n * 0.1)
    records: list[dict[str, object]] = []
    for i in range(n):
        if i < train_end:
            split = "train"
        elif i < validation_end:
            split = "validation"
        else:
            split = "test"
        records.append(
            {
                "text": f"sentence {i}",
                "p": p,
                "label": i % 2,
                "split": split,
            }
        )
    return records


def write_labels(path: Path, records: list[dict[str, object]]) -> Path:
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    return path


def deterministic_score(text: str) -> float:
    digest = hashlib.sha256(text.encode()).digest()
    return int.from_bytes(digest[:4], "big") / 2**32


class FakeDoc:
    def __init__(self, cats: dict[str, float]) -> None:
        self.cats = cats


class FakeNlp:
    """Фейковый spaCy-пайплайн: запоминает вызовы, отдаёт скоры по хэшу текста."""

    def __init__(self, scores: dict[str, float] | None = None) -> None:
        self.scores = scores or {}
        self.trained: bool = False
        self.to_disk_path: Path | None = None
        self.meta: dict[str, str] = {"name": "fake_model", "version": "0.0.0"}

    def begin_training(self) -> object:
        return object()

    def make_doc(self, text: str) -> FakeDoc:
        return FakeDoc({"unacceptable": 0.0, "acceptable": 0.5})

    def update(self, examples: list[object], sgd: object = None, drop: float = 0.0) -> None:
        self.trained = True

    def pipe(self, texts: list[str], batch_size: int = 64) -> list[FakeDoc]:
        docs: list[FakeDoc] = []
        for text in texts:
            score = self.scores.get(text, deterministic_score(text))
            docs.append(FakeDoc({"unacceptable": 1.0 - score, "acceptable": score}))
        return docs

    def to_disk(self, path: str | Path) -> None:
        self.to_disk_path = Path(path)
        self.to_disk_path.mkdir(parents=True, exist_ok=True)
        (self.to_disk_path / "weights.bin").write_bytes(b"fake weights")


class FakeIso:
    """Фейковая изотоника: возвращает пороги, отсортированные по x."""

    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs

    def fit(self, x: list[float], y: list[float]) -> None:
        pairs = sorted(zip(x, y, strict=True))
        self.X_thresholds_ = [pair[0] for pair in pairs]
        self.y_thresholds_ = [pair[1] for pair in pairs]


@pytest.fixture()
def fake_pipeline(monkeypatch: pytest.MonkeyPatch) -> FakeNlp:
    fake = FakeNlp()
    monkeypatch.setattr(train_mod, "_build_pipeline", lambda language, architecture="reduce": fake)

    def fake_training(
        nlp: FakeNlp,
        train_records: list[dict[str, object]],
        validation_records: list[dict[str, object]],
        config: TrainingConfig,
    ) -> dict[str, object]:
        nlp.trained = True
        return {"epochs_run": 7, "best_epoch": 4, "trainable_params": 123}

    monkeypatch.setattr(train_mod, "_run_training", fake_training)
    monkeypatch.setattr(train_mod, "_sklearn_isotonic", lambda: FakeIso)
    return fake


def test_training_config_regularization_defaults() -> None:
    """F1-D16: дропаут 0.2 и weight decay по умолчанию (рекомендация ревью)."""
    config = train_mod.TrainingConfig(language=_RU)
    assert config.dropout == 0.2
    assert config.l2 == 0.02
    assert config.l2_is_weight_decay is True


def test_validate_config_l2() -> None:
    with pytest.raises(InvalidConfigError, match="l2"):
        train_mod._validate_config(train_mod.TrainingConfig(language=_RU, l2=-0.1))


def test_apply_dropout_sets_rate_on_tree() -> None:
    """_apply_dropout расставляет rate по слоям Dropout дерева textcat.

    Кастомный цикл идёт мимо nlp.update, поэтому spaCy-механизм
    (textcat.update -> set_dropout_rate) не срабатывает сам.
    """
    thinc_layers = pytest.importorskip("thinc.layers")
    thinc_api = pytest.importorskip("thinc.api")
    dropout_layer = thinc_layers.Dropout(0.0)
    model = thinc_api.Model(
        "textcat", lambda m, X, is_train: (X, lambda dY: dY), layers=[dropout_layer]
    )
    fake_nlp = types.SimpleNamespace(
        get_pipe=lambda name: types.SimpleNamespace(model=model)
    )
    train_mod._apply_dropout(fake_nlp, 0.2)
    assert dropout_layer.attrs["dropout_rate"] == 0.2
    train_mod._apply_dropout(fake_nlp, 0.0)
    assert dropout_layer.attrs["dropout_rate"] == 0.0


def test_apply_optimizer_settings() -> None:
    """_apply_optimizer_settings трогает ровно атрибуты контракта thinc."""
    class FakeOpt:
        L2: float = 0.01
        L2_is_weight_decay: bool = True

    opt = FakeOpt()
    train_mod._apply_optimizer_settings(opt, l2=0.02, l2_is_weight_decay=True)
    assert opt.L2 == 0.02
    assert opt.L2_is_weight_decay is True


def test_build_textcat_config_reduce() -> None:
    """F1-D17: архитектура 'reduce' повторяет прежний TEXTCAT_MODEL."""
    config = train_mod.build_textcat_config("reduce")
    assert config["@architectures"] == "spacy.TextCatReduce.v1"
    assert config["exclusive_classes"] is True
    assert config["use_reduce_mean"] is True
    assert config["use_reduce_first"] is False
    tok2vec = config["tok2vec"]
    assert tok2vec["@architectures"] == "spacy.HashEmbedCNN.v2"
    assert tok2vec["pretrained_vectors"] is True
    assert tok2vec["width"] == 64
    assert tok2vec["depth"] == 2
    assert tok2vec["embed_size"] == 64
    assert tok2vec["window_size"] == 2
    assert tok2vec["maxout_pieces"] == 1
    assert tok2vec["subword_features"] is False


def test_build_textcat_config_attention() -> None:
    """F1-D17: архитектура 'attention' — TextCatParametricAttention с
    консервативным tok2vec (width 96, embed_size 2000, subword_features)."""
    config = train_mod.build_textcat_config("attention")
    assert config["@architectures"] == "spacy.TextCatParametricAttention.v1"
    assert config["exclusive_classes"] is True
    assert config["nO"] is None
    assert "use_reduce_mean" not in config  # пулинг делает внимание, не reduce
    tok2vec = config["tok2vec"]
    assert tok2vec["@architectures"] == "spacy.HashEmbedCNN.v2"
    assert tok2vec["pretrained_vectors"] is True
    assert tok2vec["width"] == 96
    assert tok2vec["depth"] == 2
    assert tok2vec["embed_size"] == 2000
    assert tok2vec["window_size"] == 1
    assert tok2vec["maxout_pieces"] == 3
    assert tok2vec["subword_features"] is True


def test_build_textcat_config_mean_max() -> None:
    """F1-D17: архитектура 'mean-max' — конкатенация global mean и max.

    Идея сопровождающего: совместный учёт локального (наличие сбоя где
    угодно — max) и глобального (средний уровень текста — mean) признаков
    приемлемости. Цена: +128 параметров к softmax-входу.
    """
    config = train_mod.build_textcat_config("mean-max")
    assert config["@architectures"] == "spacy.TextCatReduce.v1"
    assert config["use_reduce_mean"] is True
    assert config["use_reduce_max"] is True
    assert config["use_reduce_first"] is False
    assert config["use_reduce_last"] is False
    assert config["tok2vec"] == train_mod.build_textcat_config("reduce")["tok2vec"]


def test_validate_config_unknown_architecture() -> None:
    with pytest.raises(InvalidConfigError, match="architecture"):
        train_mod._validate_config(train_mod.TrainingConfig(language=_RU, architecture="bow"))


def test_chunked_splits_evenly_and_unevenly() -> None:
    """F1-D18: чанкер валидации — равные чанки + хвост, без потерь."""
    seq = list(range(7))
    chunks = train_mod._chunked(seq, 3)
    assert chunks == [[0, 1, 2], [3, 4, 5], [6]]
    assert [x for chunk in chunks for x in chunk] == seq
    assert train_mod._chunked([], 4) == []
    assert train_mod._chunked([1], 4) == [[1]]


def test_records_from_splits() -> None:
    records = records_from_splits(
        [{"text": "a", "p": 0.5, "label": 0}],
        [{"text": "b", "p": 0.6, "label": 1}],
        [{"text": "c", "p": 0.7, "label": 0}],
    )
    assert [record["split"] for record in records] == ["train", "validation", "test"]
    assert records[1] == {"text": "b", "p": 0.6, "label": 1, "split": "validation"}


def test_limit_records_keeps_split_proportions() -> None:
    records = make_records(1000)
    limited = train_mod.limit_records(records, 100)
    splits: dict[str, int] = {}
    for record in limited:
        splits[str(record["split"])] = splits.get(str(record["split"]), 0) + 1
    assert splits == {"train": 80, "validation": 10, "test": 10}
    assert len(limited) == 100


def test_load_dataset_records(monkeypatch: pytest.MonkeyPatch) -> None:
    """Штатная загрузка датасета: ревизия и конфиг передаются в load_dataset."""
    calls: list[tuple[object, ...]] = []

    class FakeDatasetDict(dict[str, list[dict[str, object]]]):
        pass

    def fake_load_dataset(
        dataset_name: str, language: str, revision: str | None = None
    ) -> FakeDatasetDict:
        calls.append((dataset_name, language, revision))
        return FakeDatasetDict(
            {
                "train": [{"text": "a", "p": 0.5, "label": 0}],
                "validation": [{"text": "b", "p": 0.6, "label": 1}],
                "test": [{"text": "c", "p": 0.7, "label": 0}],
            }
        )

    monkeypatch.setitem(
        sys.modules, "datasets", type("M", (), {"load_dataset": staticmethod(fake_load_dataset)})
    )
    records = load_dataset_records(_RU, revision="abc123")
    assert calls == [("bond005/accept", "ru", "abc123")]
    assert [record["split"] for record in records] == ["train", "validation", "test"]


def test_validate_records_empty() -> None:
    with pytest.raises(InvalidConfigError, match="empty"):
        validate_records([])


def test_validate_records_missing_fields() -> None:
    with pytest.raises(InvalidConfigError, match="text"):
        validate_records([{"p": 0.5, "label": 0, "split": "train"}])
    with pytest.raises(InvalidConfigError, match="text"):
        validate_records([{"text": "   ", "p": 0.5, "label": 0, "split": "train"}])
    with pytest.raises(InvalidConfigError, match="p"):
        validate_records([{"text": "ok", "label": 0, "split": "train"}])
    with pytest.raises(InvalidConfigError, match="label"):
        validate_records([{"text": "ok", "p": 0.5, "split": "train"}])
    with pytest.raises(InvalidConfigError, match="split"):
        validate_records([{"text": "ok", "p": 0.5, "label": 0}])


def test_validate_records_out_of_range() -> None:
    with pytest.raises(InvalidConfigError, match=r"\[0, 1\]"):
        validate_records([{"text": "ok", "p": 1.5, "label": 0, "split": "train"}])
    with pytest.raises(InvalidConfigError, match=r"\{0, 1\}"):
        validate_records([{"text": "ok", "p": 0.5, "label": 2, "split": "train"}])
    with pytest.raises(InvalidConfigError, match=r"\{0, 1\}"):
        validate_records([{"text": "ok", "p": 0.5, "label": "1", "split": "train"}])
    with pytest.raises(InvalidConfigError, match="split"):
        validate_records([{"text": "ok", "p": 0.5, "label": 0, "split": "calibration"}])


def test_config_validation() -> None:
    with pytest.raises(InvalidConfigError, match="iterations"):
        train_mod._validate_config(TrainingConfig(language=_RU, iterations=0))
    with pytest.raises(InvalidConfigError, match="batch"):
        train_mod._validate_config(
            TrainingConfig(language=_RU, batch_words_start=8000, batch_words_stop=64)
        )
    with pytest.raises(InvalidConfigError, match="dropout"):
        train_mod._validate_config(TrainingConfig(language=_RU, dropout=0.9))
    with pytest.raises(InvalidConfigError, match="seed"):
        train_mod._validate_config(TrainingConfig(language=_RU, train_seed=-1))


def test_train_student_unknown_language(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def fail_if_called(language: str) -> None:
        raise AssertionError("pipeline must not be built for an unknown language")

    monkeypatch.setattr(train_mod, "_build_pipeline", fail_if_called)
    records = make_records(10)
    with pytest.raises(InvalidConfigError, match="language"):
        train_student(
            records,
            TrainingConfig(language="de"),
            tmp_path / "out",
            label_file=write_labels(tmp_path / "labels.jsonl", records),
        )


def test_train_student_positive_share_gate(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """train-сплит с 95% позитивных прерывает запуск до построения пайплайна."""

    def fail_if_called(language: str) -> None:
        raise AssertionError("pipeline must not be built when the share gate fails")

    monkeypatch.setattr(train_mod, "_build_pipeline", fail_if_called)
    records = make_records(100)
    skewed = [dict(record, label=1 if i % 20 != 0 else 0) for i, record in enumerate(records)]
    with pytest.raises(InvalidConfigError, match="positive share"):
        train_student(
            skewed,
            TrainingConfig(language=_RU),
            tmp_path / "out",
            label_file=write_labels(tmp_path / "labels.jsonl", records),
        )


def test_train_student_writes_artifacts(fake_pipeline: FakeNlp, tmp_path: Path) -> None:
    records = make_records(20)
    label_file = write_labels(tmp_path / "labels.jsonl", records)
    config = TrainingConfig(language=_RU, dataset_revision="abc123")
    out = train_student(records, config, tmp_path / "out", label_file=label_file)
    assert out == tmp_path / "out"
    assert (out / "model" / "weights.bin").exists()
    calibration = json.loads((out / "calibration.json").read_text(encoding="utf-8"))
    assert calibration["kind"] == "isotonic"
    assert isinstance(calibration["x"], list)
    assert len(calibration["x"]) == len(calibration["y"]) >= 2
    metadata = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["language"] == _RU
    assert metadata["label_names"] == ["unacceptable", "acceptable"]
    assert metadata["base_model"] == {"name": "fake_model", "version": "0.0.0"}
    assert metadata["dataset"]["revision"] == "abc123"
    assert (
        metadata["dataset"]["local_label_sha256"]
        == hashlib.sha256(label_file.read_bytes()).hexdigest()
    )
    assert metadata["training"]["iterations"] == 300
    assert metadata["training"]["patience"] == 10
    assert metadata["training"]["epochs_run"] == 7
    assert metadata["training"]["best_epoch"] == 4
    assert metadata["training"]["trainable_params"] == 123
    assert metadata["training"]["textcat_model"]["@architectures"] == "spacy.TextCatReduce.v1"
    assert metadata["training"]["textcat_model"]["use_reduce_mean"] is True
    assert metadata["training"]["textcat_model"]["tok2vec"]["pretrained_vectors"] is True
    assert metadata["training"]["textcat_model"]["tok2vec"]["subword_features"] is False
    assert metadata["training"]["textcat_model"]["tok2vec"]["embed_size"] == 64
    assert metadata["training"]["textcat_model"]["tok2vec"]["width"] == 64
    assert metadata["training"]["textcat_model"]["tok2vec"]["depth"] == 2
    assert metadata["training"]["textcat_model"]["tok2vec"]["window_size"] == 2
    assert metadata["training"]["textcat_model"]["tok2vec"]["maxout_pieces"] == 1
    assert metadata["positive_share"]["train"] == pytest.approx(0.5)
    assert fake_pipeline.trained
    assert fake_pipeline.to_disk_path == out / "model"


def test_train_student_determinism(fake_pipeline: FakeNlp, tmp_path: Path) -> None:
    records = make_records(30)
    label_file = write_labels(tmp_path / "labels.jsonl", records)
    first = train_student(
        records, TrainingConfig(language=_EN), tmp_path / "first", label_file=label_file
    )
    second = train_student(
        records, TrainingConfig(language=_EN), tmp_path / "second", label_file=label_file
    )
    for name in ("model/weights.bin", "calibration.json", "metadata.json"):
        assert (first / name).read_bytes() == (second / name).read_bytes(), name


def test_missing_label_file(fake_pipeline: FakeNlp, tmp_path: Path) -> None:
    records = make_records(10)
    with pytest.raises(InvalidConfigError, match="label file"):
        train_student(
            records,
            TrainingConfig(language=_RU),
            tmp_path / "out",
            label_file=tmp_path / "absent.jsonl",
        )


def test_early_stop_semantics() -> None:
    """Остановка после patience эпох без улучшения; лучшая эпоха — argmin."""
    # монотонное улучшение — не останавливаемся
    assert train_mod._early_stop([0.5, 0.4, 0.3], 3) == (False, 3)
    # плато после эпохи 1: при patience=2 стоп на третьей
    assert train_mod._early_stop([0.5, 0.4, 0.45, 0.46], 2) == (True, 2)
    # улучшение на последней эпохе — не останавливаемся
    assert train_mod._early_stop([0.5, 0.4, 0.45, 0.35], 2) == (False, 4)
    # patience=0 — стоп сразу после первой эпохи без улучшения
    assert train_mod._early_stop([0.5, 0.6], 0) == (True, 1)


def test_validate_config_patience() -> None:
    with pytest.raises(InvalidConfigError, match="patience"):
        train_mod._validate_config(TrainingConfig(language=_RU, patience=-1))


def test_calibration_too_few_scores(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Меньше двух различных сырых скоров → калибровка прерывается, а не пропускается."""
    fake = FakeNlp(scores={"sentence 8": 0.5, "sentence 9": 0.5})
    monkeypatch.setattr(train_mod, "_build_pipeline", lambda language, architecture="reduce": fake)

    def fake_training(
        nlp: object, train_records: object, validation_records: object, config: object
    ) -> None:
        pass

    monkeypatch.setattr(train_mod, "_run_training", fake_training)
    monkeypatch.setattr(train_mod, "_sklearn_isotonic", lambda: FakeIso)
    records = make_records(10)  # validation: "sentence 8", "sentence 9"
    with pytest.raises(InvalidConfigError, match="calibration"):
        train_student(
            records,
            TrainingConfig(language=_RU),
            tmp_path / "out",
            label_file=write_labels(tmp_path / "labels.jsonl", records),
        )


def test_soft_ce_and_gradient() -> None:
    """Мягкая CE: минимум при q=p, нулевой градиент при совпадении."""
    import numpy as np

    q = np.array([0.9, 0.1, 0.5])
    p = np.array([1.0, 0.0, 0.5])
    # -(ln0.9 + ln0.9 + (0.5·ln0.5)·2)/3 = (2·0.10536 + 0.69315)/3
    assert train_mod._soft_ce(q, p) == pytest.approx(0.3013, abs=1e-3)
    # при q=p градиент нулевой, лосс минимален
    assert np.allclose(train_mod._soft_ce_grad(p, p), np.zeros_like(p))
    assert train_mod._soft_ce(p, p) == pytest.approx(0.23105, abs=1e-3)  # (0+0+ln2)/3
    # уклонение от p увеличивает лосс
    q2 = np.array([0.5, 0.5, 0.5])
    assert train_mod._soft_ce(q2, p) > train_mod._soft_ce(p, p)
