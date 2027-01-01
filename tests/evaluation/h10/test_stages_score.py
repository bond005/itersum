"""H10-D5a веха 3: этап score → scores.parquet по контракту D4a (офлайн).

Фейковая фабрика адаптеров даёт детерминированные векторы без torch; тесты
закрепляют схему полей, набор конфигураций (156 ячеек на язык при полном
объединении из 180), статусы excluded/overflow/failed с причинами, исключения,
резюме, переиспользование кодировок, подсчёты токенов и счётчики событий.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from itersum.evaluation.h10.encoders import FakeAdapterFactory, FakeHandle
from itersum.evaluation.h10.errors import IntegrityError, InvalidInputError
from itersum.evaluation.h10.matching import match_pair
from itersum.evaluation.h10.stages_score import full_inventory, run_score
from itersum.evaluation.h10.tables import (
    SCORE_FIELDS,
    SCORE_OPTIONAL,
    read_table,
)

SCORES_ALLOWED = set(SCORE_FIELDS) | set(SCORE_OPTIONAL)


def write_jsonl(tmp_path: Path, name: str, rows: list[dict[str, Any]]) -> Path:
    path = tmp_path / name
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


def make_tables(tmp_path: Path, *, task: dict[str, Any] | None = None,
                pair: dict[str, Any] | None = None,
                candidate: dict[str, Any] | None = None,
                reference: dict[str, Any] | None = None) -> tuple[Path, Path, Path]:
    tasks = task or {
        "task_id": "t1", "track": "A", "task": "grounded_qa", "language": "en",
        "domain": "science", "topic_id": "top1", "group_id": "g1",
        "split": "development", "instruction": "Q1", "evidence_ids": [],
        "reference_id": "r1", "target_bin": "long", "provenance": "expert",
        "reserved": False,
    }
    pairs = pair or {
        "pair_id": "p1", "task_id": "t1", "candidate_id": "c1", "origin": "qwen",
        "variant": "core", "bin_ref": "long", "bin_cand": "long", "status": "ok",
    }
    texts = [
        candidate or {
            "text_id": "c1", "source_ids": [], "language": "en", "role": "candidate",
            "text": "candidate one two", "sha256": "a" * 64, "sections": [],
            "lengths": {},
        },
        reference or {
            "text_id": "r1", "source_ids": [], "language": "en", "role": "reference",
            "text": "reference one two", "sha256": "b" * 64, "sections": [],
            "lengths": {},
        },
    ]
    return (
        write_jsonl(tmp_path, "tasks", [tasks]),
        write_jsonl(tmp_path, "pairs", [pairs]),
        write_jsonl(tmp_path, "texts", texts),
    )


class CountingFactory:
    """Обёртка фабрики: считает вызовы hidden_states по (модель, слой)."""

    def __init__(self, seed: int = 42) -> None:
        self._inner = FakeAdapterFactory(seed)
        self.calls: list[tuple[str, int]] = []

    def handle(self, key: str) -> FakeHandle:
        handle = self._inner.handle(key)
        for layer in range(handle.layers[0], handle.layers[1] + 1):
            original = handle.encoder(layer).hidden_states

            def counting(chunk_ids, *, _layer: int = layer, _original=original):
                self.calls.append((key, _layer))
                return _original(chunk_ids)

            handle.encoder(layer).hidden_states = counting  # type: ignore[method-assign]
        return handle


class NaNFactory(FakeAdapterFactory):
    """Фабрика с NaN-векторами: ячейки обязаны стать failed/nonfinite."""

    def handle(self, key: str) -> FakeHandle:
        handle = super().handle(key)
        for layer in range(handle.layers[0], handle.layers[1] + 1):
            encoder = handle.encoder(layer)
            original = encoder.hidden_states

            def nan_states(chunk_ids, *, _original=original):
                hidden = _original(chunk_ids)
                return np.full_like(hidden, np.nan)

            encoder.hidden_states = nan_states  # type: ignore[method-assign]
        return handle


class ExplodingFactory(FakeAdapterFactory):
    """Фабрика, роняющая bge: ячейки bge обязаны стать failed."""

    def handle(self, key: str) -> FakeHandle:
        if key == "bge":
            raise RuntimeError("boom")
        return super().handle(key)


def run(tmp_path: Path, configs: list[str], *, factory=None) -> dict[str, int]:
    tasks, pairs, texts = make_tables(tmp_path)
    return run_score(
        pairs, texts, tasks, tmp_path,
        run_id="r1",
        configs=configs,
        adapter_factory=factory or FakeAdapterFactory(),
    )


def score_rows(tmp_path: Path) -> list[dict[str, Any]]:
    return read_table(tmp_path / "scores.parquet", SCORE_FIELDS, SCORE_OPTIONAL)


class TestFullInventory:
    def test_union_of_180(self):
        refs = full_inventory()
        assert len(refs) == 180
        by_key: dict[str, int] = {}
        for ref in refs:
            by_key[ref.key] = by_key.get(ref.key, 0) + 1
        assert by_key == {"gte": 36, "bge": 72, "mbert": 12, "xlmr": 12, "mnli": 24, "rosberta": 24}

    def test_156_per_language(self):
        refs = full_inventory()
        for language in ("en", "ru"):
            applicable = [ref for ref in refs if language in ref.languages]
            assert len(applicable) == 156


class TestFieldContract:
    def test_d4a_schema_and_values(self, tmp_path):
        run(tmp_path, ["gte:4:full", "mbert:9:window"])
        rows = score_rows(tmp_path)
        assert len(rows) == 2
        factory = FakeAdapterFactory()
        gte = factory.handle("gte").encoder(4)
        mbert = factory.handle("mbert").encoder(9)
        expected_full = match_pair("candidate one two", "reference one two", gte, "full")
        expected_window = match_pair("candidate one two", "reference one two", mbert, "window")
        for row in rows:
            assert set(row) <= SCORES_ALLOWED
            assert row["status"] == "ok"
            assert row["n_ref"] == 3 + 2  # 3 слова + обрамление
            assert row["n_cand"] == 3 + 2
            if row["mode"] == "full":
                assert row["model"] == "Alibaba-NLP/gte-multilingual-base"
                assert row["limit"] == 8192
                assert row["windows_ref"] == 1
                assert row["windows_cand"] == 1
                assert (row["p"], row["r"], row["f1"]) == pytest.approx(expected_full)
            else:
                assert row["model"] == "bert-base-multilingual-cased"
                assert row["limit"] == 512
                assert (row["p"], row["r"], row["f1"]) == pytest.approx(expected_window)
            assert isinstance(row["elapsed_ms"], float) and row["elapsed_ms"] >= 0
            assert row["peak_bytes"] is None
            assert row["reason"] is None
            assert isinstance(row["f1"], float)

    def test_language_inventory_156_rows(self, tmp_path):
        run(tmp_path, [f"{r.key}:{r.layer}:{r.mode}" for r in full_inventory()])
        rows = score_rows(tmp_path)
        assert len(rows) == 156  # EN-пара: mnli есть, rosberta нет
        models = {row["model"] for row in rows}
        assert "FacebookAI/roberta-large-mnli" in models
        assert "ai-forever/ru-en-RoSBERTa" not in models

    def test_ru_pair_uses_rosberta_not_mnli(self, tmp_path):
        tasks, pairs, texts = make_tables(
            tmp_path,
            task={
                "task_id": "t1", "track": "A", "task": "grounded_qa", "language": "ru",
                "domain": "science", "topic_id": "top1", "group_id": "g1",
                "split": "development", "instruction": "Q1", "evidence_ids": [],
                "reference_id": "r1", "target_bin": "long", "provenance": "expert",
                "reserved": False,
            },
            candidate={
                "text_id": "c1", "source_ids": [], "language": "ru", "role": "candidate",
                "text": "ответ один два", "sha256": "a" * 64, "sections": [], "lengths": {},
            },
            reference={
                "text_id": "r1", "source_ids": [], "language": "ru", "role": "reference",
                "text": "эталон один два", "sha256": "b" * 64, "sections": [], "lengths": {},
            },
        )
        run_score(pairs, texts, tasks, tmp_path, run_id="r1",
                  configs=["mnli:19:window", "rosberta:20:window"],
                  adapter_factory=FakeAdapterFactory())
        rows = score_rows(tmp_path)
        assert {row["model"] for row in rows} == {"ai-forever/ru-en-RoSBERTa"}
        assert len(rows) == 1


class TestStatuses:
    def test_non_ok_pair_excluded(self, tmp_path):
        tasks, pairs, texts = make_tables(
            tmp_path,
            pair={"pair_id": "p1", "task_id": "t1", "candidate_id": "c1",
                  "origin": "qwen", "variant": "core", "bin_ref": "long",
                  "bin_cand": "long", "status": "failed", "reason": "generation error"},
        )
        counts = run_score(pairs, texts, tasks, tmp_path, run_id="r1",
                           configs=["gte:1:full"], adapter_factory=FakeAdapterFactory())
        rows = score_rows(tmp_path)
        assert len(rows) == 1
        assert rows[0]["status"] == "excluded"
        assert rows[0]["reason"] == "pair_status"
        assert rows[0]["p"] is None
        assert counts == {"rows_in": 1, "rows_ok": 0, "rows_excluded": 1,
                          "rows_failed": 0, "rows_pending": 0}

    def test_missing_candidate_text(self, tmp_path):
        tasks, pairs, texts = make_tables(
            tmp_path,
            pair={"pair_id": "p1", "task_id": "t1", "candidate_id": "missing",
                  "origin": "qwen", "variant": "core", "bin_ref": "long",
                  "bin_cand": "long", "status": "ok"},
        )
        run_score(pairs, texts, tasks, tmp_path, run_id="r1",
                  configs=["gte:1:full"], adapter_factory=FakeAdapterFactory())
        rows = score_rows(tmp_path)
        assert rows[0]["status"] == "excluded"
        assert rows[0]["reason"] == "missing_text"

    def test_empty_side_excluded(self, tmp_path):
        tasks, pairs, texts = make_tables(
            tmp_path,
            candidate={"text_id": "c1", "source_ids": [], "language": "en",
                       "role": "candidate", "text": "  ", "sha256": "a" * 64,
                       "sections": [], "lengths": {}},
        )
        run_score(pairs, texts, tasks, tmp_path, run_id="r1",
                  configs=["gte:1:full"], adapter_factory=FakeAdapterFactory())
        rows = score_rows(tmp_path)
        assert rows[0]["status"] == "excluded"
        assert rows[0]["reason"] == "empty_side"

    def test_language_mismatch_excluded(self, tmp_path):
        tasks, pairs, texts = make_tables(
            tmp_path,
            candidate={"text_id": "c1", "source_ids": [], "language": "ru",
                       "role": "candidate", "text": "ответ", "sha256": "a" * 64,
                       "sections": [], "lengths": {}},
        )
        run_score(pairs, texts, tasks, tmp_path, run_id="r1",
                  configs=["gte:1:full"], adapter_factory=FakeAdapterFactory())
        rows = score_rows(tmp_path)
        assert rows[0]["status"] == "excluded"
        assert rows[0]["reason"] == "language_mismatch"

    def test_full_overflow(self, tmp_path):
        huge = " ".join(str(i) for i in range(8191))
        tasks, pairs, texts = make_tables(
            tmp_path,
            candidate={"text_id": "c1", "source_ids": [], "language": "en",
                       "role": "candidate", "text": huge, "sha256": "a" * 64,
                       "sections": [], "lengths": {}},
        )
        run_score(pairs, texts, tasks, tmp_path, run_id="r1",
                  configs=["gte:1:full", "gte:1:window"], adapter_factory=FakeAdapterFactory())
        rows = {row["mode"]: row for row in score_rows(tmp_path)}
        assert rows["full"]["status"] == "overflow"
        assert rows["full"]["p"] is None
        assert rows["full"]["n_cand"] == 8191 + 2
        assert rows["window"]["status"] == "ok"
        assert np.isfinite(rows["window"]["f1"])

    def test_failed_adapter(self, tmp_path):
        run(tmp_path, ["gte:1:full", "bge:1:full"], factory=ExplodingFactory())
        rows = {row["model"]: row for row in score_rows(tmp_path)}
        assert rows["Alibaba-NLP/gte-multilingual-base"]["status"] == "ok"
        failed = rows["BAAI/bge-m3"]
        assert failed["status"] == "failed"
        assert "boom" in failed["reason"]

    def test_nonfinite_failed(self, tmp_path):
        run(tmp_path, ["gte:1:full"], factory=NaNFactory())
        rows = score_rows(tmp_path)
        assert rows[0]["status"] == "failed"
        assert rows[0]["reason"] == "nonfinite"

    def test_pair_unknown_task_integrity(self, tmp_path):
        tasks, pairs, texts = make_tables(
            tmp_path,
            pair={"pair_id": "p1", "task_id": "ghost", "candidate_id": "c1",
                  "origin": "qwen", "variant": "core", "bin_ref": "long",
                  "bin_cand": "long", "status": "ok"},
        )
        with pytest.raises(IntegrityError):
            run_score(pairs, texts, tasks, tmp_path, run_id="r1",
                      configs=["gte:1:full"], adapter_factory=FakeAdapterFactory())

    def test_duplicate_pair_ids(self, tmp_path):
        tasks_path, pairs_path, texts_path = make_tables(tmp_path)
        pair_row = {
            "pair_id": "p1", "task_id": "t1", "candidate_id": "c1", "origin": "qwen",
            "variant": "core", "bin_ref": "long", "bin_cand": "long", "status": "ok",
        }
        with open(pairs_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(pair_row) + "\n")
        with pytest.raises(IntegrityError):
            run_score(pairs_path, texts_path, tasks_path, tmp_path, run_id="r1",
                      configs=["gte:1:full"], adapter_factory=FakeAdapterFactory())

    def test_unknown_config(self, tmp_path):
        with pytest.raises(InvalidInputError):
            run(tmp_path, ["nope:1:full"])


class TestReuseAndResume:
    def test_short_side_encodes_once_per_layer(self, tmp_path):
        factory = CountingFactory()
        run(tmp_path, ["gte:4:full", "gte:4:window", "gte:4:prefix"], factory=factory)
        # Короткие стороны: один чанк на сторону, общий для всех трёх режимов.
        assert sorted(factory.calls) == [("gte", 4), ("gte", 4)]

    def test_resume_skips_valid_cells(self, tmp_path):
        run(tmp_path, ["gte:1:full", "mbert:9:window"])
        before = score_rows(tmp_path)
        factory = CountingFactory()
        tasks, pairs, texts = make_tables(tmp_path)
        run_score(pairs, texts, tasks, tmp_path, run_id="r1",
                  configs=["gte:1:full", "mbert:9:window"], adapter_factory=factory)
        after = score_rows(tmp_path)
        assert factory.calls == []  # ничего не пересчитано
        assert before == after

    def test_changed_pair_recomputed_only(self, tmp_path):
        tasks_rows = [
            {"task_id": "t1", "track": "A", "task": "grounded_qa", "language": "en",
             "domain": "science", "topic_id": "top1", "group_id": "g1",
             "split": "development", "instruction": "Q1", "evidence_ids": [],
             "reference_id": "r1", "target_bin": "long", "provenance": "expert",
             "reserved": False},
            {"task_id": "t2", "track": "A", "task": "grounded_qa", "language": "en",
             "domain": "science", "topic_id": "top2", "group_id": "g2",
             "split": "development", "instruction": "Q2", "evidence_ids": [],
             "reference_id": "r2", "target_bin": "long", "provenance": "expert",
             "reserved": False},
        ]
        pairs_rows = [
            {"pair_id": "p1", "task_id": "t1", "candidate_id": "c1", "origin": "qwen",
             "variant": "core", "bin_ref": "long", "bin_cand": "long", "status": "ok"},
            {"pair_id": "p2", "task_id": "t2", "candidate_id": "c2", "origin": "qwen",
             "variant": "core", "bin_ref": "long", "bin_cand": "long", "status": "ok"},
        ]
        text_rows = [
            {"text_id": "c1", "source_ids": [], "language": "en", "role": "candidate",
             "text": "candidate one two", "sha256": "a" * 64, "sections": [], "lengths": {}},
            {"text_id": "r1", "source_ids": [], "language": "en", "role": "reference",
             "text": "reference one two", "sha256": "b" * 64, "sections": [], "lengths": {}},
            {"text_id": "c2", "source_ids": [], "language": "en", "role": "candidate",
             "text": "candidate three four", "sha256": "c" * 64, "sections": [], "lengths": {}},
            {"text_id": "r2", "source_ids": [], "language": "en", "role": "reference",
             "text": "reference three four", "sha256": "d" * 64, "sections": [], "lengths": {}},
        ]
        tasks = write_jsonl(tmp_path, "tasks", tasks_rows)
        pairs = write_jsonl(tmp_path, "pairs", pairs_rows)
        texts = write_jsonl(tmp_path, "texts", text_rows)
        run_score(pairs, texts, tasks, tmp_path, run_id="r1",
                  configs=["gte:1:full", "mbert:9:window"], adapter_factory=FakeAdapterFactory())
        f1_before = {row["pair_id"]: row["f1"] for row in score_rows(tmp_path)}
        # Меняем текст кандидата p1 (та же пара по ключу — хеш входа меняется).
        text_rows[0]["text"] = "changed candidate text"
        text_rows[0]["sha256"] = "e" * 64
        texts = write_jsonl(tmp_path, "texts", text_rows)
        factory = CountingFactory()
        run_score(pairs, texts, tasks, tmp_path, run_id="r1",
                  configs=["gte:1:full", "mbert:9:window"], adapter_factory=factory)
        # Пересчитаны только ячейки p1: по 2 стороны × 2 модели.
        assert sorted(factory.calls) == [("gte", 1), ("gte", 1), ("mbert", 9), ("mbert", 9)]
        f1_after = {row["pair_id"]: row["f1"] for row in score_rows(tmp_path)}
        assert f1_before["p2"] == f1_after["p2"]
        assert f1_before["p1"] != f1_after["p1"]

    def test_deterministic(self, tmp_path):
        run(tmp_path, ["gte:1:full", "mbert:9:window"])
        first = [row["f1"] for row in score_rows(tmp_path)]
        run(tmp_path, ["gte:1:full", "mbert:9:window"])
        second = [row["f1"] for row in score_rows(tmp_path)]
        assert first == second


class TestOutputs:
    def test_exclusions_written(self, tmp_path):
        tasks, pairs, texts = make_tables(
            tmp_path,
            pair={"pair_id": "p1", "task_id": "t1", "candidate_id": "c1",
                  "origin": "qwen", "variant": "core", "bin_ref": "long",
                  "bin_cand": "long", "status": "failed", "reason": "generation error"},
        )
        run_score(pairs, texts, tasks, tmp_path, run_id="r1",
                  configs=["gte:1:full"], adapter_factory=FakeAdapterFactory())
        exclusions = read_table(
            tmp_path / "exclusions.jsonl",
            ("event_id", "stage", "item_id", "reason", "detail"),
        )
        assert len(exclusions) == 1
        assert exclusions[0]["stage"] == "score"
        assert exclusions[0]["item_id"] == "p1"
        assert exclusions[0]["reason"] == "pair_status"

    def test_events_rows_in_identity(self, tmp_path):
        run(tmp_path, ["gte:1:full", "mbert:9:window"])
        events = [
            json.loads(line)
            for line in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        completion = next(event for event in events if event["kind"] == "completion")
        assert (
            completion["rows_in"]
            == completion["rows_ok"]
            + completion["rows_excluded"]
            + completion["rows_failed"]
            + completion["rows_pending"]
        )
        assert completion["rows_in"] == 2

    def test_atomic_write_no_temp_left(self, tmp_path):
        run(tmp_path, ["gte:1:full"])
        assert (tmp_path / "scores.parquet").exists()
        assert not list(tmp_path.glob("*.tmp"))
