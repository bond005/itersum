"""E5 tests: ItersumLM adapter, stop handling, include-pack, postprocessing."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from itersum.config import ClientConfig, SummarizerConfig
from itersum.evaluation import TASKS_DIR
from itersum.evaluation import lm_eval_backend as backend
from itersum.result import SummaryResult, UsageStats

METRICS = ("rouge-1", "rouge-2", "rouge-l", "bertscore")


def make_config() -> SummarizerConfig:
    return SummarizerConfig(
        max_input_tokens=4096,
        client=ClientConfig(model="gpt-4o-mini"),
    )


def make_request(context: str, gen_kwargs: dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(args=(context, gen_kwargs), task_name="some_task")


# -- greedy overrides (E5 example 1) --


def test_generate_until_applies_greedy_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[SummarizerConfig] = []

    async def fake_summarize(
        text: str, config: SummarizerConfig, question: str | None = None
    ) -> SummaryResult:
        captured.append(config)
        return SummaryResult(text="summary", usage=UsageStats())

    monkeypatch.setattr(backend, "summarize_async", fake_summarize)
    base = SummarizerConfig(
        max_input_tokens=8192,
        client=ClientConfig(model="gpt-4o-mini"),
        n_candidates=3,
        n_candidates_final=5,
        sampling_temperatures=(0.3, 0.7, 1.0),
    )
    model = backend.ItersumLM(base)
    outputs = model.generate_until(
        [make_request("context text", {"until": [], "max_gen_toks": 128})]
    )
    assert outputs == ["summary"]
    effective = captured[0]
    assert effective.n_candidates == 1
    assert effective.n_candidates_final == 1
    assert effective.sampling_temperatures == (0.0,)
    assert effective.max_completion_tokens == 128
    assert effective.trace is False


def test_generate_until_defaults_without_max_gen_toks(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[SummarizerConfig] = []

    async def fake_summarize(
        text: str, config: SummarizerConfig, question: str | None = None
    ) -> SummaryResult:
        captured.append(config)
        return SummaryResult(text="summary", usage=UsageStats())

    monkeypatch.setattr(backend, "summarize_async", fake_summarize)
    model = backend.ItersumLM(make_config())
    # old-style request shape: (context, until_list) without gen kwargs
    request = SimpleNamespace(args=("context", ["STOP"]), task_name="some_task")
    assert model.generate_until([request]) == ["summary"]
    assert captured[0].max_completion_tokens == make_config().max_completion_tokens


# -- stop sequences (E5 example 2) --


def test_truncate_at_stop() -> None:
    assert backend.truncate_at_stop("a STOP b", ["STOP"]) == "a "
    assert backend.truncate_at_stop("a b c", ["STOP"]) == "a b c"
    assert backend.truncate_at_stop("x Z y STOP z", ["Z", "STOP"]) == "x "
    assert backend.truncate_at_stop("first X second Y", ["Y", "X"]) == "first "
    assert backend.truncate_at_stop("untouched", []) == "untouched"
    assert backend.truncate_at_stop("untouched", [""]) == "untouched"


def test_generate_until_applies_until(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_summarize(
        text: str, config: SummarizerConfig, question: str | None = None
    ) -> SummaryResult:
        return SummaryResult(text="answer with STOP trailing", usage=UsageStats())

    monkeypatch.setattr(backend, "summarize_async", fake_summarize)
    model = backend.ItersumLM(make_config())
    outputs = model.generate_until([make_request("q", {"until": ["STOP"], "max_gen_toks": 64})])
    assert outputs == ["answer with "]


def test_generate_until_contains_document_failures(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from itersum.exceptions import AllCandidatesRejectedError

    calls = 0

    async def fake_summarize(
        text: str, config: SummarizerConfig, question: str | None = None
    ) -> SummaryResult:
        nonlocal calls
        calls += 1
        if text == "failing":
            raise AllCandidatesRejectedError("truncated, truncated")
        return SummaryResult(text="ok", usage=UsageStats())

    monkeypatch.setattr(backend, "summarize_async", fake_summarize)
    model = backend.ItersumLM(make_config())
    with caplog.at_level("WARNING"):
        outputs = model.generate_until(
            [
                make_request("failing", {"until": [], "max_gen_toks": 128}),
                make_request("healthy", {"until": [], "max_gen_toks": 128}),
            ]
        )
    assert outputs == ["", "ok"]  # the failed document is skipped, the rest survive
    assert calls == 2
    assert "failing" in caplog.text or "truncated" in caplog.text


# -- unsupported modes and the import guard (E5 examples 3-4) --


def test_loglikelihood_not_implemented() -> None:
    model = backend.ItersumLM(make_config())
    with pytest.raises(NotImplementedError, match="generation-only"):
        model.loglikelihood([])
    with pytest.raises(NotImplementedError, match="generation-only"):
        model.loglikelihood_rolling([])


# -- QA context split (E10 example 5) --


def test_split_qa_context() -> None:
    assert backend.split_qa_context("Кто автор?\n\nДокумент.", "\n\n") == (
        "Кто автор?",
        "Документ.",
    )
    assert backend.split_qa_context("без разделителя", "\n\n") == (None, "без разделителя")
    assert backend.split_qa_context("?\n\n", "\n\n") == (None, "?\n\n")  # пустой документ
    assert backend.split_qa_context("\n\nДокумент.", "\n\n") == (
        None,
        "\n\nДокумент.",
    )  # пустой вопрос


def test_generate_until_splits_registered_qa_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[tuple[str, str | None]] = []

    async def fake_summarize(
        text: str, config: SummarizerConfig, question: str | None = None
    ) -> SummaryResult:
        captured.append((text, question))
        return SummaryResult(text="answer", usage=UsageStats())

    monkeypatch.setattr(backend, "summarize_async", fake_summarize)
    monkeypatch.setattr(backend, "QA_TASK_SEPARATORS", {"qa_task": "\n\n"})
    model = backend.ItersumLM(make_config())
    request = SimpleNamespace(args=("Кто автор?\n\nТекст документа.", {}), task_name="qa_task")
    assert model.generate_until([request]) == ["answer"]
    assert captured == [("Текст документа.", "Кто автор?")]


def test_generate_until_leaves_unregistered_context_whole(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[tuple[str, str | None]] = []

    async def fake_summarize(
        text: str, config: SummarizerConfig, question: str | None = None
    ) -> SummaryResult:
        captured.append((text, question))
        return SummaryResult(text="summary", usage=UsageStats())

    monkeypatch.setattr(backend, "summarize_async", fake_summarize)
    monkeypatch.setattr(backend, "QA_TASK_SEPARATORS", {"qa_task": "\n\n"})
    model = backend.ItersumLM(make_config())
    request = SimpleNamespace(args=("Вопрос?\n\nДокумент.", {}), task_name="other_task")
    assert model.generate_until([request]) == ["summary"]
    assert captured == [("Вопрос?\n\nДокумент.", None)]


# -- QMSum query extraction (E5-D6) --


def test_parse_qmsum_context() -> None:
    context = (
        "You are given a meeting transcript.\n\nTranscript:\n"
        "Alice: hello.\nBob: bye.\n\n"
        "Query: Query: Summarize the discussion about the remote control.\n\nAnswer:"
    )
    question, document = backend.parse_qmsum_context(context)
    assert question == "Summarize the discussion about the remote control."
    assert document.startswith("You are given a meeting transcript.")
    assert document.endswith("Bob: bye.")
    assert "Query:" not in document


def test_parse_qmsum_context_without_marker() -> None:
    context = "просто текст без маркера"
    assert backend.parse_qmsum_context(context) == (None, context)


def test_parse_qmsum_context_with_empty_question() -> None:
    context = "Текст.\n\nQuery: \n\nAnswer:"
    assert backend.parse_qmsum_context(context) == (None, context)


def test_parse_qmsum_context_without_answer_marker() -> None:
    context = "Текст.\n\nQuery: Простой вопрос без маркера ответа."
    question, document = backend.parse_qmsum_context(context)
    assert question == "Простой вопрос без маркера ответа."
    assert document == "Текст."


def test_generate_until_qmsum_passes_extracted_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[tuple[str, str | None]] = []

    async def fake_summarize(
        text: str, config: SummarizerConfig, question: str | None = None
    ) -> SummaryResult:
        captured.append((text, question))
        return SummaryResult(text="answer", usage=UsageStats())

    monkeypatch.setattr(backend, "summarize_async", fake_summarize)
    monkeypatch.setattr(
        backend, "QA_TASK_PARSERS", {"longbench_qmsum": backend.parse_qmsum_context}
    )
    model = backend.ItersumLM(make_config())
    context = (
        "Instructions.\n\nTranscript:\nspeaker turns.\n\n"
        "Query: Query: Who designed the remote?\n\nAnswer:"
    )
    request = SimpleNamespace(args=(context, {}), task_name="longbench_qmsum")
    assert model.generate_until([request]) == ["answer"]
    assert captured == [
        ("Instructions.\n\nTranscript:\nspeaker turns.", "Who designed the remote?")
    ]


# -- E10: парсеры QA-контекстов и нижняя граница лимита ответа --


def test_parse_longbench_qa_context() -> None:
    context = (
        "Answer the question based on the given passages.\n\n"
        "The following are given passages.\nПассаж текста.\n\n"
        "Answer the question based on the given passages. Only give me the answer.\n\n"
        "Question: Question: Кто основал компанию?\nAnswer:"
    )
    question, document = backend.parse_longbench_qa_context(context)
    assert question == "Кто основал компанию?"
    assert document.startswith("Answer the question based on the given passages.")
    assert "Question:" not in document


def test_parse_longbench_qa_context_without_marker() -> None:
    context = "просто текст"
    assert backend.parse_longbench_qa_context(context) == (None, context)


def test_parse_libra_context() -> None:
    context = "Контекст документа.\n\nВопрос: Кто автор?\nОтвет:"
    question, document = backend.parse_libra_context(context)
    assert question == "Кто автор?"
    assert document == "Контекст документа."


def test_qa_parsers_registry_covers_all_tasks() -> None:
    for task in (
        "longbench_qmsum",
        "longbench_2wikimqa",
        "longbench_hotpotqa",
        "longbench_musique",
    ):
        assert task in backend.QA_TASK_PARSERS
    for task in ("ru_2wikimultihopqa", "librusec_mhqa"):
        assert task in backend.QA_TASK_PARSERS


def test_effective_config_clamps_task_cap_to_the_config_floor() -> None:
    config = make_config()
    clamped = backend.effective_config(config, 32)
    assert clamped.max_completion_tokens == 64  # пол ниже 64 (B1)
    capped = backend.effective_config(config, 128)
    assert capped.max_completion_tokens == 128
    assert capped.n_candidates == 1
    assert capped.sampling_temperatures == (0.0,)


def test_missing_lm_eval_raises_pinned_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    real_find_spec = importlib.util.find_spec

    def fake_find_spec(name: str, path: Any = None) -> Any:
        return None if name == "lm_eval" else real_find_spec(name, path)

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
    with pytest.raises(ImportError, match="65a25f43"):
        backend._load_lm_eval()  # noqa: SLF001 — the guarded entry point


# -- локальная задача longbook_sum_eng (E6 example 5) --


def test_include_pack_yaml_contract() -> None:
    longbook = (TASKS_DIR / "longbook_sum_eng.yaml").read_text(encoding="utf-8")
    # Самодостаточная локальная задача (вместо include-пака — отклонение
    # записано в E6-D1): json/parquet-билдер, локальный файл данных и
    # нативная метрика rougeLsum.
    assert "dataset_path: parquet" in longbook
    assert "data_files: data/ladder-data/infinitebench/longbook_sum_eng.parquet" in longbook
    assert "test_split: train" in longbook
    assert "process_results: !function utils.process_results_rouge" in longbook
    # QMSum needs no override: the native longbench_qmsum task already renders
    # the query into doc_to_text (verified against the pinned harness).
    assert not (TASKS_DIR / "qmsum_query.yaml").exists()


def test_libra_yaml_contract() -> None:
    # E10-D1: локальные задачи LIBRA с вопросом в конце контекста; обработчик
    # parse_libra_context выделяет его в ItersumLM.
    for name in ("ru_2wikimultihopqa", "librusec_mhqa"):
        yaml_text = (TASKS_DIR / f"{name}.yaml").read_text(encoding="utf-8")
        assert f"task: {name}" in yaml_text
        assert "dataset_path: ai-forever/LIBRA" in yaml_text
        assert "doc_to_text: \"{{context}}\\n\\nВопрос: {{input}}\\nОтвет:\"" in yaml_text
        assert "process_results: !function utils.process_results_qa_em_f1" in yaml_text
        assert "max_gen_toks: 64" in yaml_text


def test_qa_em_f1_hand_values() -> None:
    from itersum.evaluation.tasks import utils

    assert utils.process_results_qa_em_f1(
        {"positive_outputs": ["Удилхильда Гаммертингенская"]}, ["Удилхильда Гаммертингенская."]
    ) == {"em": 1.0, "f1": 1.0}
    assert utils.process_results_qa_em_f1(
        {"positive_outputs": ["Племянника"]}, ["племянник"]
    )["em"] == 0.0
    result = utils.process_results_qa_em_f1(
        {"positive_outputs": ["A", "B"]}, ["B"]
    )
    assert result["em"] == 1.0 and result["f1"] == 1.0
    assert utils.process_results_qa_em_f1({"positive_outputs": []}, ["x"]) == {
        "em": 0.0,
        "f1": 0.0,
    }
    assert utils.process_results_qa_em_f1({"positive_outputs": ["x"]}, [""]) == {
        "em": 0.0,
        "f1": 0.0,
    }


# -- postprocessing namespace (E5 example 6) --


def test_postprocess_samples_namespace(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    received: list[tuple[list[str], list[str]]] = []

    def fake_compute_metrics(
        candidates: object,
        references: object,
        lang: str,
        metrics: object,
        **kwargs: object,
    ) -> dict[str, float | list[float]]:
        received.append((list(cast(Any, candidates)), list(cast(Any, references))))
        return {name: 0.5 for name in METRICS}

    monkeypatch.setattr(backend, "compute_metrics", fake_compute_metrics)
    samples: dict[str, Any] = {
        "task_a": [
            {"target": "ref1", "resps": [["pred1"]]},
            {"target": "ref2", "resps": [["pred2"]]},
        ],
        "task_b": [
            {"target": None, "resps": [["pred3"]]},
            {"target": "ref4", "resps": [[]]},
            {"target": "ref5", "resps": [["pred5"]]},
        ],
        "task_c": [
            {"target": "ref6", "resps": [[""]]},
        ],
    }
    post = backend.postprocess_samples(samples, lang="en", metrics=METRICS, cache_dir=tmp_path)
    assert set(post.metrics) == {"task_a", "task_b"}
    assert post.metrics["task_a"]["rouge-2"] == pytest.approx(0.5)
    assert post.skipped == {"task_b": 2, "task_c": 1}
    assert received[0] == (["pred1", "pred2"], ["ref1", "ref2"])
    assert received[1] == (["pred5"], ["ref5"])


def test_engine_cache_is_per_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    """Регрессия E6: движок (и его asyncio.Lock) не переиспользуется между
    циклами событий, но делится внутри одного цикла (регрессия E5: лимиты
    клиента общие для всех документов прогона)."""
    import asyncio

    import itersum.api as api_module
    import itersum.core.summarizer as summarizer_module

    created: list[object] = []

    class FakeEngine:
        def __init__(self, config: SummarizerConfig) -> None:
            created.append(self)

    monkeypatch.setattr(api_module, "_ENGINES", {})
    monkeypatch.setattr(summarizer_module, "IterativeSummarizer", FakeEngine)
    config = make_config()

    async def use_engine(times: int) -> None:
        for _ in range(times):
            api_module._engine(config)

    asyncio.run(use_engine(1))
    asyncio.run(use_engine(1))
    assert len(created) == 2  # a fresh engine per event loop
    asyncio.run(use_engine(3))
    assert len(created) == 3  # shared within one loop
