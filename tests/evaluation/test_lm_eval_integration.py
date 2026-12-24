"""E5 integration: ItersumLM inside the real harness (marked `model`).

Требует установленного lm-evaluation-harness; проверяет приёмку E5 на малой
выборке: ``max_gen_toks`` перетекает в лимит ответа, ``until`` обрезает вывод.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("lm_eval")

import lm_eval  # noqa: E402
from lm_eval.tasks import TaskManager  # noqa: E402

from itersum.config import ClientConfig, SummarizerConfig  # noqa: E402
from itersum.evaluation import lm_eval_backend as backend  # noqa: E402
from itersum.result import SummaryResult, UsageStats  # noqa: E402

pytestmark = pytest.mark.model


def write_smoke_task(tmp_path: Path, until: bool) -> str:
    (tmp_path / "smoke.jsonl").write_text(
        '{"doc": "Context text number one.", "target": "Reference one"}\n'
        '{"doc": "Context text number two.", "target": "Reference two"}\n',
        encoding="utf-8",
    )
    (tmp_path / "utils.py").write_text(
        'def process_smoke(doc, results):\n'
        '    return {"smoke": int(doc["target"] == results[0])}\n'
        "\n"
        "def smoke_metric(items):\n"
        "    return sum(items) / len(items)\n",
        encoding="utf-8",
    )
    until_line = '  until: ["-END"]' if until else "  until: []"
    (tmp_path / "smoke.yaml").write_text(
        "task: smoke_task\n"
        "dataset_path: json\n"
        "dataset_kwargs:\n"
        f"  data_files: {tmp_path / 'smoke.jsonl'}\n"
        "test_split: train\n"
        "output_type: generate_until\n"
        'doc_to_text: "{{doc}}"\n'
        'doc_to_target: ""\n'
        "process_results: !function utils.process_smoke\n"
        "metric_list:\n"
        "  - metric: !function utils.smoke_metric\n"
        "    aggregation: mean\n"
        "    higher_is_better: true\n"
        "generation_kwargs:\n"
        f"{until_line}\n"
        "  max_gen_toks: 64\n"
        "  do_sample: false\n"
        "  temperature: 0.0\n",
        encoding="utf-8",
    )
    return str(tmp_path)


def make_config() -> SummarizerConfig:
    return SummarizerConfig(max_input_tokens=4096, client=ClientConfig(model="gpt-4o-mini"))


def test_real_harness_length_and_stopping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    include_path = write_smoke_task(tmp_path, until=True)
    captured: list[int] = []

    async def fake_summarize(text: str, config: SummarizerConfig) -> SummaryResult:
        captured.append(config.max_completion_tokens)
        return SummaryResult(text="SUMM-END-tail", usage=UsageStats())

    monkeypatch.setattr(backend, "summarize_async", fake_summarize)
    model = backend.ItersumLM(make_config())
    task_manager = TaskManager(include_path=include_path, include_defaults=False)
    results = lm_eval.simple_evaluate(
        model=model, tasks=["smoke_task"], task_manager=task_manager, limit=2
    )
    samples = results["samples"]["smoke_task"]
    assert [sample["resps"][0][0] for sample in samples] == ["SUMM", "SUMM"]
    assert captured == [64, 64]  # max_gen_toks flows into max_completion_tokens
