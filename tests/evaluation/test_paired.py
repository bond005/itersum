"""E1 tests: paired comparison against the truncated single-pass baseline."""

from __future__ import annotations

from pathlib import Path

import pytest

from itersum.config import ClientConfig, SummarizerConfig
from itersum.evaluation import paired
from itersum.result import SummaryResult, UsageStats

METRICS = ("rouge-1", "rouge-2", "rouge-l", "bertscore")


def make_config() -> SummarizerConfig:
    return SummarizerConfig(
        max_input_tokens=4096,
        client=ClientConfig(model="gpt-4o-mini"),
        n_candidates=1,
        n_candidates_final=1,
    )


def make_result(text: str, *, requests: int = 1, output_tokens: int = 5) -> SummaryResult:
    return SummaryResult(
        text=text,
        usage=UsageStats(requests=requests, input_tokens=10, output_tokens=output_tokens),
    )


class ScriptedSummarizer:
    """Fake summarize_async: one scripted result (or error) per call index."""

    def __init__(self, scripted: list[object]) -> None:
        self._scripted = scripted
        self.received: list[str] = []
        self.calls = 0

    async def __call__(self, text: str, config: SummarizerConfig) -> SummaryResult:
        index = self.calls
        self.calls += 1
        self.received.append(text)
        outcome = self._scripted[index]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome  # type: ignore[return-value]


def rows_without_time(rows: tuple[paired.PairedRow, ...]) -> list[tuple[object, ...]]:
    return [
        (
            row.id,
            row.method,
            row.summary,
            row.length_tokens,
            row.requests,
            row.input_tokens,
            row.output_tokens,
            row.cache_hits,
            row.error,
        )
        for row in rows
    ]


# -- truncation and identical limits (E1 examples 1-2) --


class WordCounter:
    """Fake counter: one token per word, truncation keeps a word prefix."""

    def count(self, text: str) -> int:
        return len(text.split())

    def truncate(self, text: str, limit: int) -> str:
        return " ".join(text.split()[:limit])


def test_truncate_first_tokens_word_counter() -> None:
    text = " ".join(f"w{i}" for i in range(1000))
    truncated = paired.truncate_first_tokens(text, 500, WordCounter())  # type: ignore[arg-type]
    assert truncated == " ".join(f"w{i}" for i in range(500))


async def test_run_paired_baseline_gets_truncated_text(monkeypatch: pytest.MonkeyPatch) -> None:
    config = make_config()
    document = paired.PairedDocument(
        id="doc1",
        text=" ".join(f"w{i}" for i in range(2000)),
        reference="gold",
    )
    summarizer = ScriptedSummarizer(
        [make_result("short baseline"), make_result("full summary")]
    )
    monkeypatch.setattr(paired, "summarize_async", summarizer)
    rows = await paired.run_paired([document], config)
    assert len(rows) == 2
    baseline_text, full_text = summarizer.received
    assert baseline_text != full_text
    assert len(baseline_text.split()) < len(full_text.split())
    # the baseline arm respects the configured payload budget
    counter = paired._make_counter(config)  # noqa: SLF001
    assert counter.count(baseline_text) <= config.payload_usable(counter)


async def test_run_paired_usage_and_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    config = make_config()
    documents = [
        paired.PairedDocument(id="d1", text="first document text", reference="r1"),
        paired.PairedDocument(id="d2", text="second document text", reference="r2"),
    ]
    summarizer = ScriptedSummarizer(
        [make_result("b1", requests=2, output_tokens=3) for _ in range(4)]
    )
    monkeypatch.setattr(paired, "summarize_async", summarizer)
    rows = await paired.run_paired(documents, config)
    assert [row.method for row in rows] == ["baseline", "itersum", "baseline", "itersum"]
    assert [row.id for row in rows] == ["d1", "d1", "d2", "d2"]
    for row in rows:
        assert row.summary in {"b1"}
        assert row.requests == 2
        assert row.output_tokens == 3
        assert row.wall_time_s >= 0.0
        assert row.error is None


# -- reference guard (E1 example 4) --


async def test_reference_never_reaches_generation(monkeypatch: pytest.MonkeyPatch) -> None:
    config = make_config()
    distinctive_reference = "UNIQUE_GOLD_REFERENCE_9f3a"
    document = paired.PairedDocument(
        id="doc1", text="plain document body text", reference=distinctive_reference
    )
    summarizer = ScriptedSummarizer([make_result("b"), make_result("i")])
    monkeypatch.setattr(paired, "summarize_async", summarizer)
    await paired.run_paired([document], config)
    assert summarizer.received == [document.text, document.text]  # reference never sent
    assert all(distinctive_reference not in text for text in summarizer.received)


# -- error containment (E1 example 3) --


async def test_error_containment_per_arm(monkeypatch: pytest.MonkeyPatch) -> None:
    config = make_config()
    documents = [
        paired.PairedDocument(id="d1", text="ok document", reference="r1"),
        paired.PairedDocument(id="d2", text="failing document", reference="r2"),
    ]
    failure = RuntimeError("boom")
    summarizer = ScriptedSummarizer(
        [make_result("b1"), make_result("i1"), failure, make_result("i2")]
    )
    monkeypatch.setattr(paired, "summarize_async", summarizer)
    rows = await paired.run_paired(documents, config)
    assert len(rows) == 4
    failed = [row for row in rows if row.error is not None]
    assert len(failed) == 1
    assert failed[0].id == "d2" and failed[0].method == "baseline"
    assert failed[0].error is not None and "boom" in failed[0].error
    assert failed[0].summary == "" and failed[0].requests == 0


# -- deltas (E1 example 5) and determinism (E1 example 6) --


async def test_compute_deltas_per_id(monkeypatch: pytest.MonkeyPatch) -> None:
    config = make_config()
    documents = [
        paired.PairedDocument(id="d1", text="one", reference="r1"),
        paired.PairedDocument(id="d2", text="two", reference="r2"),
        paired.PairedDocument(id="d3", text="three", reference="r3"),
    ]
    summarizer = ScriptedSummarizer(
        [
            make_result("bb"),
            make_result("iiiii"),
            make_result("b2"),
            RuntimeError("boom"),
            make_result("b3"),
            make_result("i3333"),
        ]
    )
    monkeypatch.setattr(paired, "summarize_async", summarizer)

    scripted: list[tuple[str, str]] = []

    def fake_compute_metrics(
        candidates: object, references: object, lang: str, metrics: object, **kwargs: object
    ) -> dict[str, float | list[float]]:
        scripted.append((str(candidates), str(references)))
        return {name: len(str(candidates)) * 1.0 for name in METRICS}

    monkeypatch.setattr(paired, "compute_metrics", fake_compute_metrics)
    rows = await paired.run_paired(documents, config)
    report = paired.compute_deltas(rows, documents, lang="en", metrics=METRICS)
    assert report.excluded_ids == ("d2",)  # baseline arm failed
    assert set(report.by_id) == {"d1", "d3"}
    assert report.by_id["d1"]["rouge-2"] == pytest.approx(3.0)  # len("iiiii") - len("bb")
    assert report.by_id["d3"]["rouge-2"] == pytest.approx(3.0)  # len("i3333") - len("b3")
    # references reached the metrics, not the generator
    assert {reference for _, reference in scripted} == {"r1", "r3"}


async def test_run_paired_deterministic(monkeypatch: pytest.MonkeyPatch) -> None:
    config = make_config()
    document = paired.PairedDocument(id="d1", text="document text", reference="r1")
    first_summarizer = ScriptedSummarizer([make_result("b1"), make_result("i1")])
    monkeypatch.setattr(paired, "summarize_async", first_summarizer)
    first = rows_without_time(await paired.run_paired([document], config))
    second_summarizer = ScriptedSummarizer([make_result("b1"), make_result("i1")])
    monkeypatch.setattr(paired, "summarize_async", second_summarizer)
    second = rows_without_time(await paired.run_paired([document], config))
    assert first == second


def test_paired_document_fields(tmp_path: Path) -> None:
    document = paired.PairedDocument(id="x", text="text", reference="ref")
    assert (document.id, document.text, document.reference) == ("x", "text", "ref")
