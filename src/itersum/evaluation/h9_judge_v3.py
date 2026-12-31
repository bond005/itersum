"""H9-D8 (v3): reference-based judge labels via Ragas Simple Criteria Scoring.

Судья видит ТОЛЬКО пару «кандидат C против эталона R» (обе стороны — саммари
одного документа; документ никогда не является стороной пары) и выставляет
целочисленный балл 0–10 за полноту и точность передачи ключевой информации
эталона. Целевая метка ``Q = score / 10``. Модель-судья — Mistral-Small-4
(vLLM на «Каскаде», бесплатная); платные токены GLM не используются.

Промпт рендерится из закреплённого ``SimpleCriteriaScore`` (ragas 0.4.4) —
``to_string`` с ``user_input``/``response``/``reference``; парсинг — по
выходной pydantic-схеме. Определение критерия и инструкция заморожены в
константах ниже; их sha256 входит в identity-хеш настроек.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

from itersum.evaluation.h9_judge import (
    AttemptRecord,
    JudgeSettings,
)

# Замороженное определение критерия (H9-D8, до разметки).
CRITERIA_DEFINITION = (
    "The response is a candidate summary and the reference is a reference "
    "summary of the same source document. Score how completely and accurately "
    "the candidate conveys the key information of the reference. 0 = the "
    "candidate is about different content or contradicts the reference; "
    "2 = the candidate covers very little of the reference's key "
    "information; 5 = the candidate covers about half of the key information "
    "accurately; 8 = the candidate covers most key information with minor "
    "omissions; 10 = the candidate covers all key information of the "
    "reference accurately and completely, with no fabricated content."
)

# Фиксированная инструкция user_input (одинакова для всех пар).
USER_INPUT = (
    "Assess the candidate summary (response) against the reference summary "
    "(reference). Both summarize the same source document."
)

MIN_SCORE = 0
MAX_SCORE = 10


def criteria_identity() -> str:
    """sha256 определения критерия и инструкции (в identity настроек)."""
    payload = json.dumps(
        {"definition": CRITERIA_DEFINITION, "user_input": USER_INPUT},
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class JudgeClient(Protocol):
    """Структурный интерфейс клиента судьи (для подмены в тестах)."""

    attempts: list[AttemptRecord]

    def complete(
        self,
        prompt_text: str,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> str: ...


@dataclass(frozen=True)
class QLabel:
    """Метка v3 одного кандидата: Q = score/10 (H9-D8)."""

    judge: str
    doc_id: str
    cand_id: str
    split: str
    scale: str
    status: str  # ok | missing
    q: float | None
    score: int | None
    reason: str | None
    settings_hash: str
    cacheable: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class QLabelCache:
    """Дисковый кэш проверенных меток v3 (ключ: судья + входы + настройки)."""

    def __init__(self, cache_dir: str | os.PathLike[str], judge_name: str) -> None:
        self.cache_dir = Path(cache_dir)
        self.judge_name = judge_name

    def key(self, settings_hash: str, doc_id: str, cand_id: str) -> str:
        payload = json.dumps(
            [self.judge_name, settings_hash, doc_id, cand_id],
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str) -> QLabel | None:
        path = self.cache_dir / f"{key}.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        label = QLabel(
            judge=str(data["judge"]),
            doc_id=str(data["doc_id"]),
            cand_id=str(data["cand_id"]),
            split=str(data["split"]),
            scale=str(data["scale"]),
            status=str(data["status"]),
            q=data.get("q"),
            score=data.get("score"),
            reason=data.get("reason"),
            settings_hash=str(data["settings_hash"]),
            cacheable=bool(data.get("cacheable", True)),
        )
        return label if label.cacheable else None

    def put(self, key: str, label: QLabel) -> None:
        if not label.cacheable:
            return

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        target = self.cache_dir / f"{key}.json"
        temporary = self.cache_dir / f".{key}.{os.getpid()}.tmp"
        temporary.write_text(
            json.dumps(label.to_dict(), ensure_ascii=False, sort_keys=True),
            encoding="utf-8",
        )
        # конкурент уже мог записать это значение (общий кэш)
        with contextlib.suppress(FileNotFoundError):
            os.replace(temporary, target)


class SimpleCriteriaLabeler:
    """Разметчик v3: один вызов судьи на пару, Q = score/10 (H9-D8)."""

    def __init__(
        self,
        settings: JudgeSettings,
        client: JudgeClient,
        prompt: Any,
        cache: QLabelCache,
    ) -> None:
        self.settings = settings
        self.client = client
        self.prompt = prompt
        self.cache = cache

    def label(
        self,
        doc_id: str,
        cand_id: str,
        split: str,
        scale: str,
        candidate: str,
        reference: str,
    ) -> QLabel:
        settings_hash = self.settings.identity_hash()
        key = self.cache.key(settings_hash, doc_id, cand_id)
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        try:
            score, reason = self._score_pair(candidate, reference)
            status = "ok" if MIN_SCORE <= score <= MAX_SCORE else "missing"
        except Exception as error:  # noqa: BLE001 — прогон обязан пережить сбой
            score, reason, status = None, str(error)[:200], "missing"
        label = QLabel(
            judge=self.cache.judge_name,
            doc_id=doc_id,
            cand_id=cand_id,
            split=split,
            scale=scale,
            status=status,
            q=score / MAX_SCORE if score is not None and status == "ok" else None,
            score=score,
            reason=reason,
            settings_hash=settings_hash,
            cacheable=status == "ok",
        )
        self.cache.put(key, label)
        return label

    def _score_pair(self, candidate: str, reference: str) -> tuple[int, str]:
        from ragas.prompt.utils import extract_json

        prompt_input = self.prompt.input_model(
            user_input=USER_INPUT, response=candidate, reference=reference
        )
        text = self.prompt.to_string(prompt_input)
        last_error: RuntimeError | None = None
        for _ in range(2):
            raw = self.client.complete(text)
            try:
                output = self.prompt.output_model.model_validate_json(extract_json(raw))
                return int(output.score), str(output.reason)
            except Exception as error:
                last_error = RuntimeError(f"parse: {type(error).__name__}")
        raise last_error  # type: ignore[misc]
