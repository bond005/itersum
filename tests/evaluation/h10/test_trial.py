"""H10-D6a milestone 4: translator trial on ten QIDs (trial).

Офлайн-тесты: два фиктивных переводчика-эха, 20 B-заданий (10 QID × оба
направления), подсчёт принятых переводов по ``translation_check``, требование
≥ 18/20 до исправления, рекомендация основного переводчика по числу успехов →
стоимости → ID, код 5 (NoEligibleChoiceError), когда никто не проходит.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from itersum.evaluation.h10.errors import NoEligibleChoiceError
from itersum.evaluation.h10.providers import (
    CallFingerprint,
    FakeProvider,
    ProviderResult,
    TokenBudget,
    Usage,
)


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


class Echo(FakeProvider):
    """Переводчик-эхо: возвращает те же ID с префиксом TR."""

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
        out = [{"id": item["id"], "text": "TR " + item["text"]} for item in items]
        return ProviderResult(True, "stop", json.dumps(out, ensure_ascii=False), Usage(1, 1))


class Dropping(Echo):
    """Теряет ID ``drop`` всегда — второй провал исключает задание."""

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
        items = [item for item in json.loads(result.output) if item["id"] != self.drop]
        return ProviderResult(
            True, "stop", json.dumps(items, ensure_ascii=False), result.usage
        )


def prompts() -> dict[str, Any]:
    return {"translator": {"en": "SYSTEM-TR-EN", "ru": "SYSTEM-TR-RU"}}


def trial_tables(tmp_path: Path) -> dict[str, Path]:
    """20 B-заданий: 10 QID × оба направления; издания по два раздела."""
    edition_ru = "Заголовок.\nПервый абзац с фактами.\n\nВторой абзац с деталями."
    edition_en = "Heading.\nFirst paragraph with facts.\n\nSecond paragraph with details."
    tasks: list[dict[str, Any]] = []
    texts: list[dict[str, Any]] = []
    splits: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    for i in range(1, 11):
        for language, _source_id, ref_id in (
            ("en", "s_ru", "en_ref"),
            ("ru", "s_en", "ru_ref"),
        ):
            group = f"g{i}-{language}"
            tasks.append(
                {
                    "task_id": f"b{i}-{language}",
                    "track": "B",
                    "task": "edition",
                    "language": language,
                    "domain": "history",
                    "topic_id": f"top{i}",
                    "group_id": group,
                    "split": "development",
                    "instruction": "Compare editions.",
                    "evidence_ids": [],
                    "reference_id": f"{ref_id}{i}",
                    "target_bin": "long",
                    "provenance": "editorial",
                    "reserved": False,
                }
            )
            splits.append(
                {
                    "group_id": group,
                    "split": "development",
                    "reserved": False,
                    "source_ids": [f"s_ru{i}", f"s_en{i}"],
                }
            )
        texts.append(
            {
                "text_id": f"ru_ed{i}",
                "source_ids": [f"s_ru{i}"],
                "language": "ru",
                "role": "source",
                "text": edition_ru,
                "sha256": sha256(edition_ru),
                "sections": [
                    {"id": "lead", "start": 0, "end": len("Заголовок.\nПервый абзац с фактами.")},
                    {
                        "id": "body",
                        "start": len("Заголовок.\nПервый абзац с фактами.\n\n"),
                        "end": len(edition_ru),
                    },
                ],
                "lengths": {},
            }
        )
        texts.append(
            {
                "text_id": f"en_ed{i}",
                "source_ids": [f"s_en{i}"],
                "language": "en",
                "role": "source",
                "text": edition_en,
                "sha256": sha256(edition_en),
                "sections": [
                    {"id": "lead", "start": 0, "end": len("Heading.\nFirst paragraph with facts.")},
                    {
                        "id": "body",
                        "start": len("Heading.\nFirst paragraph with facts.\n\n"),
                        "end": len(edition_en),
                    },
                ],
                "lengths": {},
            }
        )
        texts.append(
            {
                "text_id": f"en_ref{i}",
                "source_ids": [f"s_en{i}"],
                "language": "en",
                "role": "reference",
                "text": edition_en,
                "sha256": sha256(edition_en),
                "sections": [],
                "lengths": {},
            }
        )
        texts.append(
            {
                "text_id": f"ru_ref{i}",
                "source_ids": [f"s_ru{i}"],
                "language": "ru",
                "role": "reference",
                "text": edition_ru,
                "sha256": sha256(edition_ru),
                "sections": [],
                "lengths": {},
            }
        )
        for suffix, language in (("ru", "ru"), ("en", "en")):
            sources.append(
                {
                    "source_id": f"s_{suffix}{i}",
                    "dataset": "wiki",
                    "revision": "r1",
                    "locator": "unused",
                    "retrieved_utc": "2027-01-01T00:00:00Z",
                    "language": language,
                    "license": "CC",
                    "attribution": "a",
                    "use_ok": True,
                    "send_ok": True,
                    "redistribute_ok": True,
                    "reviewer": "r",
                    "review_ref": "r1",
                    "raw_sha256": "0" * 64,
                    "clean_sha256": "0" * 64,
                    "qid": f"Q{i}",
                }
            )
    return {
        "tasks": write_jsonl(tmp_path, "tasks.jsonl", tasks),
        "texts": write_jsonl(tmp_path, "texts.jsonl", texts),
        "split": write_jsonl(tmp_path, "split.jsonl", splits),
        "sources": write_jsonl(tmp_path, "sources.jsonl", sources),
    }


def budget() -> TokenBudget:
    return TokenBudget(
        ceiling=10.0, input_cap=1_000_000, output_cap=1_000_000, price_per_million=0.0
    )


def trial(
    tmp_path: Path,
    providers: dict[str, Any],
    **kwargs: Any,
) -> dict[str, Any]:
    from itersum.evaluation.h10.trial import run_trial

    files = trial_tables(tmp_path)
    return run_trial(
        tasks=files["tasks"],
        texts=files["texts"],
        split=files["split"],
        sources=files["sources"],
        run_root=tmp_path,
        run_id="r1",
        providers=providers,
        prompts=kwargs.pop("prompts", prompts()),
        budget=kwargs.pop("budget", budget()),
        sleep=lambda _delay: None,
        **kwargs,
    )


def test_trial_both_translators_pass_and_recommend_by_id(tmp_path: Path) -> None:
    inkling = Echo(role="translator", family="inkling", name="inkling", seed=42)
    gigachat = Echo(role="translator", family="gigachat", name="gigachat", seed=43)
    payload = trial(tmp_path, {"primary": inkling, "second": gigachat})
    assert payload["recommendation"] == "gigachat"  # равные успехи и стоимость → ID
    by_family = {row["family"]: row for row in payload["families"]}
    assert by_family["inkling"]["accepted"] == 20
    assert by_family["gigachat"]["accepted"] == 20
    assert by_family["inkling"]["total"] == 20
    written = json.loads((tmp_path / "trial.json").read_text(encoding="utf-8"))
    assert written["recommendation"] == "gigachat"


def test_trial_requires_18_of_20_per_translator(tmp_path: Path) -> None:
    inkling = Echo(role="translator", family="inkling", name="inkling", seed=42)
    # Теряет ID «lead» на каждом задании — ни один перевод не проходит.
    gigachat = Dropping(drop="lead", role="translator", family="gigachat", name="gigachat", seed=43)
    payload = trial(tmp_path, {"primary": inkling, "second": gigachat})
    by_family = {row["family"]: row for row in payload["families"]}
    assert by_family["gigachat"]["accepted"] < 18
    assert by_family["inkling"]["accepted"] == 20
    assert payload["recommendation"] == "inkling"


def test_trial_no_candidate_qualifies_exits_five(tmp_path: Path) -> None:
    first = Dropping(drop="lead", role="translator", family="inkling", name="inkling", seed=42)
    second = Dropping(drop="lead", role="translator", family="gigachat", name="gigachat", seed=43)
    with pytest.raises(NoEligibleChoiceError):
        trial(tmp_path, {"primary": first, "second": second})
    written = json.loads((tmp_path / "trial.json").read_text(encoding="utf-8"))
    assert written["recommendation"] is None
    assert all(row["accepted"] < 18 for row in written["families"])


def test_trial_unknown_translator_role_rejected(tmp_path: Path) -> None:
    judge = FakeProvider(role="judge", family="glm", name="glm", seed=42)
    from itersum.evaluation.h10.errors import InvalidInputError

    with pytest.raises(InvalidInputError):
        trial(tmp_path, {"primary": judge, "second": judge})
