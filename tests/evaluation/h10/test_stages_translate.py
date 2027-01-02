"""H10-D6a milestone 2: translate stage (B editions → translations, checks)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from itersum.evaluation.h10.canonical import canonical_sha256
from itersum.evaluation.h10.errors import InvalidInputError
from itersum.evaluation.h10.providers import (
    CallFingerprint,
    FakeProvider,
    ProviderResult,
    TokenBudget,
    Usage,
)
from itersum.evaluation.h10.stages import run_translate


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_jsonl(tmp_path: Path, name: str, rows: list[dict[str, Any]]) -> Path:
    path = tmp_path / name
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


RU_EDITION = (
    "Заголовок.\nПервый абзац о предмете с фактами.\n\n"
    "Второй абзац о предмете с деталями."
)


def texts_rows() -> list[dict[str, Any]]:
    return [
        {
            "text_id": "ru_ed",
            "source_ids": ["s_ru"],
            "language": "ru",
            "role": "source",
            "text": RU_EDITION,
            "sha256": sha256(RU_EDITION),
            "sections": [
                {
                    "id": "lead",
                    "start": 0,
                    "end": len("Заголовок.\nПервый абзац о предмете с фактами."),
                },
                {
                    "id": "body",
                    "start": len("Заголовок.\nПервый абзац о предмете с фактами.\n\n"),
                    "end": len(RU_EDITION),
                },
            ],
            "lengths": {},
        },
        {
            "text_id": "en_ref",
            "source_ids": ["s_en"],
            "language": "en",
            "role": "reference",
            "text": "ENGLISH-ORIGINAL-EDITION",
            "sha256": sha256("ENGLISH-ORIGINAL-EDITION"),
            "sections": [],
            "lengths": {},
        },
    ]


def task_row(language: str = "en") -> dict[str, Any]:
    return {
        "task_id": "b1",
        "track": "B",
        "task": "edition",
        "language": language,
        "domain": "history",
        "topic_id": "top1",
        "group_id": "g1",
        "split": "development",
        "instruction": "Compare editions.",
        "evidence_ids": [],
        "reference_id": "en_ref",
        "target_bin": "long",
        "provenance": "editorial",
        "reserved": False,
    }


def split_rows() -> list[dict[str, Any]]:
    return [
        {
            "group_id": "g1",
            "split": "development",
            "reserved": False,
            "source_ids": ["s_ru", "s_en"],
        }
    ]


def sources_rows() -> list[dict[str, Any]]:
    return [
        {
            "source_id": "s_ru",
            "dataset": "wiki",
            "revision": "r1",
            "locator": "unused",
            "retrieved_utc": "2027-01-01T00:00:00Z",
            "language": "ru",
            "license": "CC",
            "attribution": "a",
            "use_ok": True,
            "send_ok": True,
            "redistribute_ok": True,
            "reviewer": "r",
            "review_ref": "r1",
            "raw_sha256": "0" * 64,
            "clean_sha256": "0" * 64,
            "qid": "Q1",
        },
        {
            "source_id": "s_en",
            "dataset": "wiki",
            "revision": "r1",
            "locator": "unused",
            "retrieved_utc": "2027-01-01T00:00:00Z",
            "language": "en",
            "license": "CC",
            "attribution": "a",
            "use_ok": True,
            "send_ok": True,
            "redistribute_ok": True,
            "reviewer": "r",
            "review_ref": "r1",
            "raw_sha256": "0" * 64,
            "clean_sha256": "0" * 64,
            "qid": "Q1",
        },
    ]


def budget() -> TokenBudget:
    return TokenBudget(
        ceiling=10.0, input_cap=1_000_000, output_cap=1_000_000, price_per_million=0.0
    )


def prompts() -> dict[str, Any]:
    return {"translator": {"en": "SYSTEM-TR-EN", "ru": "SYSTEM-TR-RU"}}


class Echo(FakeProvider):
    """Переводчик-эхо: возвращает те же ID с префиксом; парсит входной JSON."""

    def __call__(
        self,
        attempt: int,
        fingerprint: CallFingerprint,
        *,
        system: str | None = None,
        user: str = "",
    ) -> ProviderResult:
        super().__call__(attempt, fingerprint, system=system, user=user)
        try:
            payload = json.loads(user)
        except Exception:
            return ProviderResult(False, "malformed", None, None)
        items = payload if isinstance(payload, list) else payload["items"]
        if not isinstance(items, list):
            return ProviderResult(False, "malformed", None, None)
        out = [{"id": item["id"], "text": "TR " + item["text"]} for item in items]
        return ProviderResult(True, "stop", json.dumps(out, ensure_ascii=False), Usage(1, 1))


class Dropping(Echo):
    """Теряет ID ``drop``; после списка дефектов (attempt 1) — корректен."""

    def __init__(self, drop: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.drop = drop

    def __call__(
        self,
        attempt: int,
        fingerprint: CallFingerprint,
        *,
        system: str | None = None,
        user: str = "",
    ) -> ProviderResult:
        result = super().__call__(attempt, fingerprint, system=system, user=user)
        if not result.ok:
            return result
        items = json.loads(result.output)
        if attempt == 0:
            items = [item for item in items if item["id"] != self.drop]
            return ProviderResult(True, "stop", json.dumps(items, ensure_ascii=False), result.usage)
        return result


def run(
    tmp_path: Path,
    tasks: list[dict[str, Any]],
    providers: dict[str, Any],
    *,
    texts: list[dict[str, Any]] | None = None,
    split: list[dict[str, Any]] | None = None,
    sources: list[dict[str, Any]] | None = None,
    every_nth: int = 10,
    **kwargs: Any,
) -> dict[str, int]:
    money = kwargs.pop("budget", budget())
    return run_translate(
        write_jsonl(tmp_path, "tasks.jsonl", tasks),
        write_jsonl(tmp_path, "texts.jsonl", texts if texts is not None else texts_rows()),
        write_jsonl(tmp_path, "split.jsonl", split if split is not None else split_rows()),
        write_jsonl(tmp_path, "sources.jsonl", sources if sources is not None else sources_rows()),
        tmp_path,
        run_id="r1",
        providers=providers,
        every_nth=every_nth,
        prompts=prompts(),
        budget=money,
        sleep=lambda _delay: None,
        **kwargs,
    )


def test_happy_path_translation_pair_and_check(tmp_path: Path) -> None:
    echo = Echo(role="translator", family="inkling", name="inkling", seed=42)
    summary = run(tmp_path, [task_row()], {"primary": echo})
    assert summary == {
        "rows_in": 1,
        "rows_ok": 1,
        "rows_excluded": 0,
        "rows_failed": 0,
        "rows_pending": 0,
    }
    pairs = read_jsonl(tmp_path / "pairs.jsonl")
    assert len(pairs) == 1
    assert pairs[0]["variant"] == "translation"
    assert pairs[0]["origin"] == "inkling"
    assert pairs[0]["status"] == "ok"
    texts = read_jsonl(tmp_path / "texts.jsonl")
    translations = [row for row in texts if row["role"] == "translation"]
    assert len(translations) == 1
    assert translations[0]["language"] == "en"
    assert translations[0]["text"].startswith("TR Заголовок.")
    assert "TR Второй абзац" in translations[0]["text"]
    reviews = read_jsonl(tmp_path / "reviews.jsonl")
    assert len(reviews) == 1
    assert reviews[0]["kind"] == "translation_check"
    assert reviews[0]["status"] == "ok"
    assert reviews[0]["reason"] == "pass"


def test_target_edition_never_exposed(tmp_path: Path) -> None:
    echo = Echo(role="translator", family="inkling", name="inkling", seed=42)
    run(tmp_path, [task_row()], {"primary": echo})
    for _attempt, rendered in echo.inputs:
        assert "ENGLISH-ORIGINAL-EDITION" not in rendered


def test_sections_split_at_paragraphs(tmp_path: Path) -> None:
    echo = Echo(role="translator", family="inkling", name="inkling", seed=42)
    run(tmp_path, [task_row()], {"primary": echo}, texts=texts_rows())
    first_input = json.loads(echo.inputs[0][1].split("\n\n", 1)[1])
    ids = [item["id"] for item in first_input]
    assert ids == ["lead", "body"]


def test_oversized_paragraph_rejected_before_calls(tmp_path: Path) -> None:
    long_par = "word " * 5000
    texts = [
        {
            "text_id": "ru_ed",
            "source_ids": ["s_ru"],
            "language": "ru",
            "role": "source",
            "text": long_par,
            "sha256": sha256(long_par),
            "sections": [],
            "lengths": {},
        },
        texts_rows()[1],
    ]
    echo = Echo(role="translator", family="inkling", name="inkling", seed=42)
    summary = run(tmp_path, [task_row()], {"primary": echo}, texts=texts)
    assert summary["rows_failed"] == 1
    assert echo.calls == []
    pairs = read_jsonl(tmp_path / "pairs.jsonl")
    assert "oversized paragraph" in str(pairs[0]["reason"])


def test_chat_overhead_oversized_paragraph_records_failed_pair(tmp_path: Path) -> None:
    """Абзац влезает в лимит текста, но не в чат-вызов с промптом — пара
    записывается как failed, а не пропадает молча (дыра покрытия)."""
    text = "а" * 4080  # count_text 4080 ≤ 4096; count_chat с SYSTEM-TR-EN > 4096
    texts = [
        {
            "text_id": "ru_ed",
            "source_ids": ["s_ru"],
            "language": "ru",
            "role": "source",
            "text": text,
            "sha256": sha256(text),
            "sections": [],
            "lengths": {},
        },
        texts_rows()[1],
    ]
    echo = Echo(role="translator", family="inkling", name="inkling", seed=42)
    summary = run(tmp_path, [task_row()], {"primary": echo}, texts=texts)
    assert summary["rows_failed"] == 1
    assert summary["rows_ok"] == 0
    assert echo.calls == []
    pairs = read_jsonl(tmp_path / "pairs.jsonl")
    assert len(pairs) == 1
    assert pairs[0]["variant"] == "translation"
    assert pairs[0]["status"] == "failed"
    assert pairs[0]["reason"] == "oversized paragraph exceeds translation input cap"


def test_missing_id_retries_once_with_defect_list(tmp_path: Path) -> None:
    dropping = Dropping(drop="body", role="translator", family="inkling", name="inkling", seed=42)
    summary = run(tmp_path, [task_row()], {"primary": dropping})
    assert summary["rows_ok"] == 1
    attempts = read_jsonl(tmp_path / "attempts.jsonl")
    assert [row["attempt"] for row in attempts] == [0, 1]
    assert "defects" in dropping.inputs[1][1]


def test_rerun_replaces_failed_rows_without_duplicates(tmp_path: Path) -> None:
    """Повторный запуск неудачной задачи заменяет пару и отзыв, а не дублирует."""

    class AlwaysDropping(Dropping):
        def __call__(
            self,
            attempt: int,
            fingerprint: CallFingerprint,
            *,
            system: str | None = None,
            user: str = "",
        ) -> ProviderResult:
            result = super().__call__(0 if attempt else 0, fingerprint, system=system, user=user)
            items = [item for item in json.loads(result.output) if item["id"] != "body"]
            return ProviderResult(True, "stop", json.dumps(items, ensure_ascii=False), result.usage)

    bad = AlwaysDropping(
        drop="body", role="translator", family="inkling", name="inkling", seed=42
    )
    first = run(tmp_path, [task_row()], {"primary": bad})
    assert first["rows_failed"] == 1
    second = run(tmp_path, [task_row()], {"primary": bad})
    assert second["rows_failed"] == 1
    pairs = read_jsonl(tmp_path / "pairs.jsonl")
    pair_ids = [p["pair_id"] for p in pairs]
    assert len(pair_ids) == len(set(pair_ids)) == 1
    assert pairs[0]["status"] == "failed"
    reviews = read_jsonl(tmp_path / "reviews.jsonl")
    review_ids = [r["review_id"] for r in reviews]
    assert len(review_ids) == len(set(review_ids)) == 1
    assert reviews[0]["status"] == "failed"


def test_success_replaces_stale_failed_cell(tmp_path: Path) -> None:
    """Успех после неудачи вытесняет устаревшую failed-строку клетки и её отзыв."""

    class AlwaysDropping(Dropping):
        def __call__(
            self,
            attempt: int,
            fingerprint: CallFingerprint,
            *,
            system: str | None = None,
            user: str = "",
        ) -> ProviderResult:
            result = super().__call__(0 if attempt else 0, fingerprint, system=system, user=user)
            items = [item for item in json.loads(result.output) if item["id"] != "body"]
            return ProviderResult(True, "stop", json.dumps(items, ensure_ascii=False), result.usage)

    bad = AlwaysDropping(
        drop="body", role="translator", family="inkling", name="inkling", seed=42
    )
    assert run(tmp_path, [task_row()], {"primary": bad})["rows_failed"] == 1
    echo = Echo(role="translator", family="inkling", name="inkling", seed=42)
    assert run(tmp_path, [task_row()], {"primary": echo})["rows_ok"] == 1
    pairs = read_jsonl(tmp_path / "pairs.jsonl")
    assert len(pairs) == 1
    assert pairs[0]["status"] == "ok"
    reviews = read_jsonl(tmp_path / "reviews.jsonl")
    assert len(reviews) == 1
    assert reviews[0]["status"] == "ok"
    assert reviews[0]["reason"] == "pass"


def test_second_verification_failure_excludes(tmp_path: Path) -> None:
    class AlwaysDropping(Dropping):
        def __call__(
            self,
            attempt: int,
            fingerprint: CallFingerprint,
            *,
            system: str | None = None,
            user: str = "",
        ) -> ProviderResult:
            result = super().__call__(0 if attempt else 0, fingerprint, system=system, user=user)
            items = [item for item in json.loads(result.output) if item["id"] != "body"]
            return ProviderResult(True, "stop", json.dumps(items, ensure_ascii=False), result.usage)

    bad = AlwaysDropping(
        drop="body", role="translator", family="inkling", name="inkling", seed=42
    )
    summary = run(tmp_path, [task_row()], {"primary": bad})
    assert summary["rows_failed"] == 1
    attempts = read_jsonl(tmp_path / "attempts.jsonl")
    assert len(attempts) == 2
    pairs = read_jsonl(tmp_path / "pairs.jsonl")
    assert pairs[0]["status"] == "failed"
    assert "translation failed" in str(pairs[0]["reason"])


def test_every_nth_qid_gets_second_translator(tmp_path: Path) -> None:
    tasks = [
        dict(task_row(), task_id="b1", group_id="g1"),
        dict(task_row(), task_id="b2", group_id="g2", reference_id="en_ref2"),
    ]
    texts = texts_rows() + [
        {
            "text_id": "en_ref2",
            "source_ids": ["s_en2"],
            "language": "en",
            "role": "reference",
            "text": "SECOND-EDITION",
            "sha256": sha256("SECOND-EDITION"),
            "sections": [],
            "lengths": {},
        },
        {
            "text_id": "ru_ed2",
            "source_ids": ["s_ru2"],
            "language": "ru",
            "role": "source",
            "text": "Второй источник.",
            "sha256": sha256("Второй источник."),
            "sections": [],
            "lengths": {},
        },
    ]
    split = [
        {
            "group_id": "g1", "split": "development", "reserved": False,
            "source_ids": ["s_ru", "s_en"],
        },
        {
            "group_id": "g2", "split": "development", "reserved": False,
            "source_ids": ["s_ru2", "s_en2"],
        },
    ]
    sources = sources_rows() + [
        {
            "source_id": "s_ru2",
            "dataset": "wiki",
            "revision": "r1",
            "locator": "unused",
            "retrieved_utc": "2027-01-01T00:00:00Z",
            "language": "ru",
            "license": "CC",
            "attribution": "a",
            "use_ok": True,
            "send_ok": True,
            "redistribute_ok": True,
            "reviewer": "r",
            "review_ref": "r1",
            "raw_sha256": "0" * 64,
            "clean_sha256": "0" * 64,
            "qid": "Q2",
        },
        {
            "source_id": "s_en2",
            "dataset": "wiki",
            "revision": "r1",
            "locator": "unused",
            "retrieved_utc": "2027-01-01T00:00:00Z",
            "language": "en",
            "license": "CC",
            "attribution": "a",
            "use_ok": True,
            "send_ok": True,
            "redistribute_ok": True,
            "reviewer": "r",
            "review_ref": "r1",
            "raw_sha256": "0" * 64,
            "clean_sha256": "0" * 64,
            "qid": "Q2",
        },
    ]
    primary = Echo(role="translator", family="inkling", name="inkling", seed=42)
    second = Echo(role="translator", family="qwen", name="qwen", seed=43)
    summary = run(
        tmp_path, tasks, {"primary": primary, "second": second},
        texts=texts, split=split, sources=sources, every_nth=2,
    )
    assert summary["rows_ok"] == 2  # заданий выполнено
    pairs = read_jsonl(tmp_path / "pairs.jsonl")
    by_task: dict[str, set[str]] = {}
    for pair in pairs:
        by_task.setdefault(str(pair["task_id"]), set()).add(str(pair["origin"]))
    assert by_task["b1"] == {"inkling"}
    assert by_task["b2"] == {"inkling", "qwen"}


def test_missing_translation_source_is_pending(tmp_path: Path) -> None:
    texts = [texts_rows()[1]]
    echo = Echo(role="translator", family="inkling", name="inkling", seed=42)
    summary = run(tmp_path, [task_row()], {"primary": echo}, texts=texts)
    assert summary["rows_pending"] == 1
    assert echo.calls == []
    pairs = read_jsonl(tmp_path / "pairs.jsonl")
    assert pairs[0]["status"] == "pending"


def test_missing_reference_is_pending(tmp_path: Path) -> None:
    texts = [texts_rows()[0]]
    echo = Echo(role="translator", family="inkling", name="inkling", seed=42)
    summary = run(tmp_path, [task_row()], {"primary": echo}, texts=texts)
    assert summary["rows_pending"] == 1
    assert echo.calls == []


def test_external_provider_send_gate(tmp_path: Path) -> None:
    sources = [
        dict(row, send_ok=False) if row["source_id"] == "s_ru" else row
        for row in sources_rows()
    ]
    echo = Echo(
        role="translator", family="inkling", name="inkling", provider="routerai", seed=42
    )
    summary = run(tmp_path, [task_row()], {"primary": echo}, sources=sources)
    assert summary["rows_failed"] == 1
    assert echo.calls == []
    pairs = read_jsonl(tmp_path / "pairs.jsonl")
    assert "not cleared for transmission" in str(pairs[0]["reason"])


@pytest.mark.parametrize("kind", ["cascade_vllm", "llama_server"])
def test_own_infrastructure_translator_needs_no_send_ok(tmp_path: Path, kind: str) -> None:
    """Свой кластер и локальный GGUF — не внешние провайдеры (H10-D6a)."""
    sources = [
        dict(row, send_ok=False) if row["source_id"] == "s_ru" else row
        for row in sources_rows()
    ]
    echo = Echo(role="translator", family="inkling", name="inkling", provider=kind, seed=42)
    summary = run(tmp_path, [task_row()], {"primary": echo}, sources=sources)
    assert summary["rows_failed"] == 0
    assert len(echo.calls) == 1


def test_resume_idempotent(tmp_path: Path) -> None:
    echo = Echo(role="translator", family="inkling", name="inkling", seed=42)
    run(tmp_path, [task_row()], {"primary": echo})
    calls = len(echo.calls)
    run(tmp_path, [task_row()], {"primary": echo})
    assert len(echo.calls) == calls
    assert len(read_jsonl(tmp_path / "pairs.jsonl")) == 1
    assert len(read_jsonl(tmp_path / "reviews.jsonl")) == 1


def test_stable_ids(tmp_path: Path) -> None:
    echo = Echo(role="translator", family="inkling", name="inkling", seed=42)
    run(tmp_path, [task_row()], {"primary": echo})
    pairs = read_jsonl(tmp_path / "pairs.jsonl")
    translations = [
        row for row in read_jsonl(tmp_path / "texts.jsonl") if row["role"] == "translation"
    ]
    text_id = translations[0]["text_id"]
    assert pairs[0]["pair_id"] == canonical_sha256(["pair", "b1", "inkling", text_id])
    assert text_id == canonical_sha256(
        ["text", "translation", ["s_ru"], sha256(str(translations[0]["text"]))]
    )
    reviews = read_jsonl(tmp_path / "reviews.jsonl")
    assert reviews[0]["review_id"] == canonical_sha256(
        ["review", text_id, "ids_exactness", "v1", "core", "RC"]
    )


def test_non_b_tasks_excluded(tmp_path: Path) -> None:
    echo = Echo(role="translator", family="inkling", name="inkling", seed=42)
    summary = run(tmp_path, [dict(task_row(), track="A")], {"primary": echo})
    assert summary["rows_excluded"] == 1
    assert echo.calls == []
    assert not (tmp_path / "pairs.jsonl").exists()


def test_unknown_field_rejected(tmp_path: Path) -> None:
    echo = Echo(role="translator", family="inkling", name="inkling", seed=42)
    with pytest.raises(InvalidInputError):
        run(tmp_path, [dict(task_row(), extra="x")], {"primary": echo})


def test_invalid_json_output_retries_then_fails(tmp_path: Path) -> None:
    class Broken(Echo):
        def __call__(
            self,
            attempt: int,
            fingerprint: CallFingerprint,
            *,
            system: str | None = None,
            user: str = "",
        ) -> ProviderResult:
            super().__call__(attempt, fingerprint, system=system, user=user)
            return ProviderResult(True, "stop", "not json", Usage(1, 1))

    bad = Broken(role="translator", family="inkling", name="inkling", seed=42)
    summary = run(tmp_path, [task_row()], {"primary": bad})
    assert summary["rows_failed"] == 1
    attempts = read_jsonl(tmp_path / "attempts.jsonl")
    assert len(attempts) == 2


def test_ambiguous_edition_is_pending(tmp_path: Path) -> None:
    extra = {
        "text_id": "ru_ed2",
        "source_ids": ["s_ru2"],
        "language": "ru",
        "role": "source",
        "text": "Вторая русская версия.",
        "sha256": sha256("Вторая русская версия."),
        "sections": [],
        "lengths": {},
    }
    split = [
        {
            "group_id": "g1",
            "split": "development",
            "reserved": False,
            "source_ids": ["s_ru", "s_en", "s_ru2"],
        }
    ]
    echo = Echo(role="translator", family="inkling", name="inkling", seed=42)
    summary = run(
        tmp_path,
        [task_row()],
        {"primary": echo},
        texts=texts_rows() + [extra],
        split=split,
    )
    assert summary["rows_pending"] == 1
    assert echo.calls == []


def second_task_row() -> dict[str, Any]:
    return {
        "task_id": "b2",
        "track": "B",
        "task": "edition",
        "language": "en",
        "domain": "history",
        "topic_id": "top1",
        "group_id": "g1",
        "split": "development",
        "instruction": "Compare editions.",
        "evidence_ids": [],
        "reference_id": "en_ref",
        "target_bin": "long",
        "provenance": "editorial",
        "reserved": False,
    }


class CrashOnCall(Echo):
    """Успешен на первом вызове, дальше — BudgetError (имитация обрыва этапа)."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.calls_done = 0

    def __call__(
        self,
        attempt: int,
        fingerprint: CallFingerprint,
        *,
        system: str | None = None,
        user: str = "",
    ) -> ProviderResult:
        self.calls_done += 1
        if self.calls_done > 1:
            from itersum.evaluation.h10.errors import BudgetError

            raise BudgetError("simulated crash")
        return super().__call__(attempt, fingerprint, system=system, user=user)


def run_translate_two(
    tmp_path: Path,
    providers: dict[str, Any],
) -> None:
    run_translate(
        write_jsonl(tmp_path, "tasks.jsonl", [task_row(), second_task_row()]),
        write_jsonl(tmp_path, "texts.jsonl", texts_rows()),
        write_jsonl(tmp_path, "split.jsonl", split_rows()),
        write_jsonl(tmp_path, "sources.jsonl", sources_rows()),
        tmp_path,
        run_id="r1",
        providers=providers,
        every_nth=10,
        prompts=prompts(),
        budget=budget(),
        sleep=lambda _delay: None,
    )


def test_crash_mid_run_keeps_paid_results(tmp_path: Path) -> None:
    """Оплаченный результат первой задачи переживает обрыв этапа (D6b)."""
    from itersum.evaluation.h10.errors import BudgetError

    crashy = CrashOnCall(role="translator", family="inkling", name="inkling", seed=42)
    with pytest.raises(BudgetError):
        run_translate_two(tmp_path, {"primary": crashy})
    pairs = read_jsonl(tmp_path / "pairs.jsonl")
    ok_pairs = [p for p in pairs if p["status"] == "ok"]
    assert len(ok_pairs) == 1
    assert ok_pairs[0]["task_id"] == "b1"  # результат b1 сохранён
    translations = [
        r for r in read_jsonl(tmp_path / "texts.jsonl") if r["role"] == "translation"
    ]
    assert len(translations) == 1
    checks = [
        r for r in read_jsonl(tmp_path / "reviews.jsonl")
        if r["kind"] == "translation_check" and r["status"] == "ok"
    ]
    assert len(checks) == 1


def test_resume_after_crash_skips_paid_results(tmp_path: Path) -> None:
    """Повторный запуск после обрыва не переплачивает за сделанное."""
    from itersum.evaluation.h10.errors import BudgetError

    crashy = CrashOnCall(role="translator", family="inkling", name="inkling", seed=42)
    with pytest.raises(BudgetError):
        run_translate_two(tmp_path, {"primary": crashy})
    echo = Echo(role="translator", family="inkling", name="inkling", seed=42)
    run_translate_two(tmp_path, {"primary": echo})
    assert len(echo.calls) == 1  # только b2: b1 пропущен по ok-паре
    pairs = read_jsonl(tmp_path / "pairs.jsonl")
    ok_pairs = [p for p in pairs if p["status"] == "ok"]
    assert {p["task_id"] for p in ok_pairs} == {"b1", "b2"}
