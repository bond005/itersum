"""H9-D1a: automatic judge labels for GTE BERTScore layer selection.

The judge (GLM-5.3-Flash via Z.AI) produces two Ragas scores per candidate:
``S`` (Summarization Score with ``coeff=0`` — the fraction of affirmative
answers to questions derived from the document, no conciseness bonus) and
``F`` (Factual Correctness in ``mode="precision"`` — the fraction of candidate
claims supported by the document). The per-candidate target is the harmonic
mean ``H = 2·S·F/(S+F)`` (0 for two valid zeros).

Prompt texts, JSON output schemas and parsing come from the pinned Ragas
version (``H9_RAGAS_VERSION``) — the module imports the PydanticPrompt classes
of ``ragas.metrics._summarization`` and ``ragas.metrics._factual_correctness``
and renders them with ``to_string(data)``, so the judge sees exactly the Ragas
prompts. Question sets are frozen per document and reused for every candidate
of that document (H9-D1a). Only validated results are cached, keyed by inputs
and settings; resumption never repays saved labels. Text, credentials and
reasoning traces are never logged.

Модуль ленив по ragas/openai: импорт безопасен в базовой установке.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import math
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, cast

from itersum.exceptions import InvalidConfigError

# Pinned by H9-D1a; prompt hashes are computed from this version's sources.
H9_RAGAS_VERSION = "0.4.4"
H9_GLM_MODEL = "glm-5.3-flash"
H9_MISTRAL_MODEL = "mistral-small-4"
_LANGUAGES = ("en", "ru")
_ATOMICITY = ("low", "high")
_COVERAGE = ("low", "high")
_EFFORTS = ("none", "low", "high", "max")


class JudgeError(RuntimeError):
    """Транзиентный сбой судьи: ответ невалиден и не кэшируется (H9-D1a)."""


class JudgeTruncation(JudgeError):
    """Судья упёрся в лимит завершения (finish_reason='length')."""


class JudgeParseFailure(JudgeError):
    """Ответ судьи не распарсился по выходной схеме промпта."""


def harmonic_target(s: float, f: float) -> float:
    """H9-D1a target: ``2·S·F/(S+F)`` при ``S+F > 0``, иначе 0.

    Векторы: (1,1) → 1; (0,0) → 0; (0,1) → 0; (0.5,1) → 2/3. Значения вне
    [0,1] и NaN — ``InvalidConfigError`` (разметка помечается пропуском).
    """
    for name, value in (("S", s), ("F", f)):
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise InvalidConfigError(f"{name} out of [0, 1]: {value!r}")
    if s + f > 0:
        return 2 * s * f / (s + f)
    return 0.0


# -- judge settings and identity ---------------------------------------------


@dataclass(frozen=True)
class JudgeSettings:
    """Настройки судьи (H9-D1a). ``api_key`` не входит в identity-хеш.

    ``prompts_hash`` связывает запросы с закреплённой версией Ragas и
    языком инструкций; смена любого поля инвалидирует кэш разметки.
    """

    endpoint: str
    api_key: str
    model: str
    model_revision: str = ""
    temperature: float = 0.0
    max_tokens: int = 4096
    # H9-D1a (пилотная корректировка): декомпозиция утверждений длинных
    # ответов усекалась при 4096; для неё — отдельный, больший бюджет.
    # None = как max_tokens (идентичность настроек пилота сохраняется).
    claim_max_tokens: int | None = None
    # Неотключаемый ризонинг GLM-5.3-Flash делит max_tokens с ответом;
    # отдельный шаг может получать отдельное усилие (None = общее).
    claim_reasoning_effort: str | None = None
    seed: int | None = None
    thinking: bool = True
    reasoning_effort: str = "high"
    language: str = "en"
    atomicity: str = "low"
    coverage: str = "low"
    ragas_version: str = H9_RAGAS_VERSION
    prompts_hash: str = ""
    max_attempts: int = 3

    def __post_init__(self) -> None:
        if self.reasoning_effort not in _EFFORTS:
            raise InvalidConfigError(
                f"reasoning_effort: {self.reasoning_effort!r}; expected {_EFFORTS}"
            )
        if self.atomicity not in _ATOMICITY or self.coverage not in _COVERAGE:
            raise InvalidConfigError(
                f"atomicity/coverage: {self.atomicity}/{self.coverage}; "
                f"expected subsets of {_ATOMICITY}/{_COVERAGE}"
            )
        if self.language not in _LANGUAGES:
            raise InvalidConfigError(f"language: {self.language!r}; expected ru/en")
        if not self.prompts_hash:
            raise InvalidConfigError(
                "prompts_hash is required — compute it with prompts_identity()"
            )
        if self.claim_max_tokens is not None and self.claim_max_tokens <= 0:
            raise InvalidConfigError(
                f"claim_max_tokens: {self.claim_max_tokens}; expected positive"
            )
        if (
            self.claim_reasoning_effort is not None
            and self.claim_reasoning_effort not in _EFFORTS
        ):
            raise InvalidConfigError(
                f"claim_reasoning_effort: {self.claim_reasoning_effort!r}; "
                f"expected {_EFFORTS}"
            )

    def claim_budget(self) -> int:
        """Бюджет декомпозиции утверждений: отдельное значение или общий."""
        return self.claim_max_tokens if self.claim_max_tokens is not None else self.max_tokens

    def claim_effort(self) -> str:
        """Усилие ризонинга шага декомпозиции: отдельное значение или общее."""
        return (
            self.claim_reasoning_effort
            if self.claim_reasoning_effort is not None
            else self.reasoning_effort
        )

    def identity_hash(self) -> str:
        """sha256 канонических настроек без секретов (ключ кэша разметки).

        ``claim_max_tokens`` входит в payload только когда задан явно —
        иначе JSON совпадает с настройками пилота и его кэш переиспользуется.
        """
        payload: dict[str, Any] = {
            "endpoint": self.endpoint,
            "model": self.model,
            "model_revision": self.model_revision,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "seed": self.seed,
            "thinking": self.thinking,
            "reasoning_effort": self.reasoning_effort,
            "language": self.language,
            "atomicity": self.atomicity,
            "coverage": self.coverage,
            "ragas_version": self.ragas_version,
            "prompts_hash": self.prompts_hash,
            "max_attempts": self.max_attempts,
        }
        if self.claim_max_tokens is not None:
            payload["claim_max_tokens"] = self.claim_max_tokens
        if self.claim_reasoning_effort is not None:
            payload["claim_reasoning_effort"] = self.claim_reasoning_effort
        return hashlib.sha256(
            json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()


def _prompt_source_dump(prompt: Any) -> str:
    """Детерминированное описание промпта для хеша: инструкция, язык,
    выходная схема и примеры (H9-D1a фиксирует хеши инструкций)."""
    examples = []
    for item in getattr(prompt, "examples", ()) or ():
        if isinstance(item, (tuple, list)) and len(item) == 2:
            examples.append([_jsonable(item[0]), _jsonable(item[1])])
        else:
            examples.append(_jsonable(item))
    output_schema: dict[str, Any] = {}
    model = getattr(prompt, "output_model", None)
    if model is not None:
        output_schema = getattr(model, "model_json_schema", lambda: {})()
    return json.dumps(
        {
            "name": getattr(prompt, "name", ""),
            "instruction": getattr(prompt, "instruction", ""),
            "language": getattr(prompt, "language", ""),
            "output_schema": output_schema,
            "examples": examples,
        },
        ensure_ascii=False,
        sort_keys=True,
        default=str,
    )


def _jsonable(value: Any) -> Any:
    return json.loads(json.dumps(value, ensure_ascii=False, default=str))


def prompts_identity(
    extract_keyphrases: Any,
    generate_questions: Any,
    generate_answers: Any,
    claim_decomposition: Any,
    nli: Any,
) -> str:
    """sha256 набора инструкций Ragas (язык, схемы, примеры) — H9-D1a."""
    payload = json.dumps(
        [
            _prompt_source_dump(prompt)
            for prompt in (
                extract_keyphrases,
                generate_questions,
                generate_answers,
                claim_decomposition,
                nli,
            )
        ],
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_ragas_prompts(
    atomicity: str, coverage: str, language: str
) -> tuple[Any, Any, Any, Any, Any, str]:
    """Промпты закреплённой Ragas (ленивый импорт; H9-D1a).

    Возвращает ``(extract_keyphrases, generate_questions, generate_answers,
    claim_decomposition, nli, prompts_hash)``. Примеры claim-декомпозиции
    фильтруются ровно так же, как в ``FactualCorrectness.__post_init__``.
    """
    if importlib.util.find_spec("ragas") is None:
        raise ImportError(
            "H9 judge labels require the itersum[h9] extra: pip install 'itersum[h9]'"
        )
    import ragas
    from ragas.metrics._factual_correctness import FactualCorrectness
    from ragas.metrics._summarization import SummarizationScore

    if ragas.__version__ != H9_RAGAS_VERSION:
        raise InvalidConfigError(
            f"ragas {ragas.__version__} does not match the pinned "
            f"H9_RAGAS_VERSION={H9_RAGAS_VERSION}"
        )
    summary = SummarizationScore(coeff=0.0, length_penalty=False)
    factual = FactualCorrectness(
        mode="precision",
        atomicity=cast(Literal["low", "high"], atomicity),
        coverage=cast(Literal["low", "high"], coverage),
        language=language,
    )
    bundle = (
        summary.extract_keyphrases_prompt,
        summary.question_generation_prompt,
        summary.answer_generation_prompt,
        factual.claim_decomposition_prompt,
        factual.nli_prompt,
    )
    identity = prompts_identity(*bundle)
    return *bundle, identity


# -- OpenAI-compatible chat client with accounting ---------------------------


@dataclass(frozen=True)
class AttemptRecord:
    """Учёт одной попытки судьи: статус, расход и время (H9-D1a)."""

    attempt: int
    status: str
    ok: bool
    prompt_tokens: int | None
    completion_tokens: int | None
    finish_reason: str | None
    seconds: float
    error: str | None = None


@dataclass
class ChatClient:
    """OpenAI-совместимый клиент судьи: классификация ответа, повторы,
    учёт попыток. Кэширует только принятые результаты (H9-D1a)."""

    settings: JudgeSettings
    attempts: list[AttemptRecord] = field(default_factory=list)
    _client: Any = field(default=None, init=False, repr=False)

    def complete(
        self,
        prompt_text: str,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> str:
        """Один успешный ответ судьи; ``JudgeError`` иначе (повторы учтены).

        ``max_tokens``/``reasoning_effort`` переопределяют настройки для
        одного вызова (H9-D1a: отдельные бюджет и усилие шага декомпозиции;
        ризонинг GLM-5.3-Flash неотключаем и делит лимит с ответом).
        """
        last_error: JudgeError | None = None
        for attempt in range(1, self.settings.max_attempts + 1):
            start = time.monotonic()
            try:
                content, record = self._send(
                    prompt_text, attempt, max_tokens, reasoning_effort
                )
                self.attempts.append(
                    dataclasses_replace(record, seconds=time.monotonic() - start)
                )
                return content
            except JudgeError as error:
                self.attempts.append(
                    AttemptRecord(
                        attempt=attempt,
                        status="error",
                        ok=False,
                        prompt_tokens=None,
                        completion_tokens=None,
                        finish_reason=None,
                        seconds=time.monotonic() - start,
                        error=str(error),
                    )
                )
                last_error = error
                if isinstance(error, JudgeTruncation):
                    break  # повтор бесполезен: лимит тот же (H9-D1a)
                time.sleep(min(2.0 ** (attempt - 1), 10.0) + 0.5 * attempt)
        raise last_error  # type: ignore[misc]

    def _send(
        self,
        prompt_text: str,
        attempt: int,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> tuple[str, AttemptRecord]:
        client = self._get_client()
        import openai

        try:
            response = client.chat.completions.create(
                model=self.settings.model,
                messages=[{"role": "user", "content": prompt_text}],
                temperature=self.settings.temperature,
                max_tokens=max_tokens
                if max_tokens is not None
                else self.settings.max_tokens,
                seed=self.settings.seed,
                reasoning_effort=reasoning_effort
                if reasoning_effort is not None
                else self.settings.reasoning_effort,
                extra_body={"thinking": {"type": "enabled"}}
                if self.settings.thinking
                else None,
            )
        except (openai.APIConnectionError, openai.RateLimitError) as error:
            raise JudgeError(f"transient: {type(error).__name__}") from error
        except openai.APIStatusError as error:
            if 500 <= error.status_code < 600:
                raise JudgeError(f"server {error.status_code}") from error
            raise JudgeError(f"api {error.status_code}: {str(error)[:120]}") from error

        choice = response.choices[0] if response.choices else None
        finish_reason = getattr(choice, "finish_reason", None) if choice else None
        content = getattr(choice.message, "content", None) if choice else None
        usage = getattr(response, "usage", None)
        record = AttemptRecord(
            attempt=attempt,
            status="ok",
            ok=True,
            prompt_tokens=getattr(usage, "prompt_tokens", None),
            completion_tokens=getattr(usage, "completion_tokens", None),
            finish_reason=str(finish_reason) if finish_reason is not None else None,
            seconds=0.0,
        )
        if finish_reason == "length":
            raise JudgeTruncation(
                f"finish_reason='length' (max_tokens={self.settings.max_tokens})"
            )
        if not isinstance(content, str) or not content.strip():
            raise JudgeError("empty or non-string content")
        return content, record

    def _get_client(self) -> Any:
        if self._client is None:
            import openai

            self._client = openai.OpenAI(
                api_key=self.settings.api_key, base_url=self.settings.endpoint
            )
        return self._client


class JudgeClient(Protocol):
    """Структурный интерфейс клиента судьи (для подмены в тестах)."""

    attempts: list[AttemptRecord]

    def complete(
        self,
        prompt_text: str,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> str: ...


def dataclasses_replace(value: Any, **changes: Any) -> Any:
    import dataclasses

    return dataclasses.replace(value, **changes)


# -- label cache --------------------------------------------------------------


@dataclass(frozen=True)
class H9Label:
    """Разметка одного ответа кандидата (H9-D1a): S, F, H до агрегации."""

    judge: str
    doc_id: str
    cand_id: str
    status: Literal["ok", "missing"]
    s: float | None
    f: float | None
    h: float | None
    n_questions: int | None
    n_claims: int | None
    reason: str | None
    settings_hash: str
    cacheable: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> H9Label:
        status = data["status"]
        if status not in ("ok", "missing"):
            raise ValueError(f"unknown label status {status!r}")
        return cls(
            judge=str(data["judge"]),
            doc_id=str(data["doc_id"]),
            cand_id=str(data["cand_id"]),
            status=status,
            s=data.get("s"),
            f=data.get("f"),
            h=data.get("h"),
            n_questions=data.get("n_questions"),
            n_claims=data.get("n_claims"),
            reason=data.get("reason"),
            settings_hash=str(data["settings_hash"]),
            cacheable=bool(data.get("cacheable", True)),
        )


class LabelCache:
    """Дисковый кэш проверенных результатов (ключ: входы + настройки)."""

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

    def get(self, key: str) -> H9Label | None:
        path = self.cache_dir / f"{key}.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        label = H9Label.from_dict(data)
        return label if label.cacheable else None

    def put(self, key: str, label: H9Label) -> None:
        if not label.cacheable:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        target = self.cache_dir / f"{key}.json"
        temporary = self.cache_dir / f".{key}.{os.getpid()}.tmp"
        temporary.write_text(
            json.dumps(label.to_dict(), ensure_ascii=False, sort_keys=True),
            encoding="utf-8",
        )
        with contextlib.suppress(FileNotFoundError):
            os.replace(temporary, target)  # конкурент уже записал значение


class QuestionCache:
    """Замороженные наборы вопросов по документу (H9-D1a)."""

    def __init__(self, cache_dir: str | os.PathLike[str]) -> None:
        self.cache_dir = Path(cache_dir)

    def key(self, settings_hash: str, doc_id: str, document: str) -> str:
        payload = json.dumps(
            [settings_hash, doc_id, hashlib.sha256(document.encode("utf-8")).hexdigest()],
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str) -> list[str] | None:
        path = self.cache_dir / f"{key}.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        questions = data.get("questions")
        if isinstance(questions, list) and all(isinstance(q, str) for q in questions):
            return questions
        return None

    def put(self, key: str, questions: list[str]) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        target = self.cache_dir / f"{key}.json"
        temporary = self.cache_dir / f".{key}.{os.getpid()}.tmp"
        temporary.write_text(
            json.dumps({"questions": questions}, ensure_ascii=False, sort_keys=True),
            encoding="utf-8",
        )
        with contextlib.suppress(FileNotFoundError):
            os.replace(temporary, target)  # конкурент уже записал значение


# -- the labeler --------------------------------------------------------------


class H9Labeler:
    """Разметка троек (D, C, R): S из вопросов по D, F из утверждений C.

    R участвует только в BERTScore; судья видит D и C без системы и слоя
    (H9-D1a). Вопросы замораживаются по документу; разметка кэшируется
    только после полной валидации.
    """

    def __init__(
        self,
        settings: JudgeSettings,
        client: JudgeClient,
        prompts: tuple[Any, Any, Any, Any, Any],
        label_cache: LabelCache,
        question_cache: QuestionCache,
    ) -> None:
        self.settings = settings
        self.client = client
        (
            self.extract_keyphrases,
            self.generate_questions,
            self.generate_answers,
            self.claim_decomposition,
            self.nli_prompt,
        ) = prompts
        self.label_cache = label_cache
        self.question_cache = question_cache

    def label(self, doc_id: str, document: str, cand_id: str, candidate: str) -> H9Label:
        """Оценка одного кандидата; пропуск с причиной при сбое (H9-D1a)."""
        settings_hash = self.settings.identity_hash()
        key = self.label_cache.key(settings_hash, doc_id, cand_id)
        cached = self.label_cache.get(key)
        if cached is not None:
            return cached

        failures: list[str] = []
        s_value: float | None = None
        f_value: float | None = None
        n_questions: int | None = None
        n_claims: int | None = None

        try:
            questions = self._questions(doc_id, document, settings_hash)
            if not questions:
                failures.append("no questions generated")
            else:
                n_questions = len(questions)
                s_value = self._summarization_score(questions, candidate)
        except JudgeError as error:
            failures.append(f"S: {error}")

        try:
            f_value, n_claims = self._factual_correctness(document, candidate)
        except JudgeError as error:
            failures.append(f"F: {error}")

        status: Literal["ok", "missing"]
        h_value: float | None
        if failures:
            status, reason, h_value = "missing", "; ".join(failures), None
        else:
            assert s_value is not None and f_value is not None
            if not (math.isfinite(s_value) and math.isfinite(f_value)):
                status, reason, h_value = "missing", "non-finite score", None
            elif not (0.0 <= s_value <= 1.0 and 0.0 <= f_value <= 1.0):
                status, reason, h_value = "missing", "score outside [0, 1]", None
            else:
                status, reason = "ok", None
                h_value = harmonic_target(s_value, f_value)
        label = H9Label(
            judge=self.label_cache.judge_name,
            doc_id=doc_id,
            cand_id=cand_id,
            status=status,
            s=s_value if status == "ok" else None,
            f=f_value if status == "ok" else None,
            h=h_value,
            n_questions=n_questions,
            n_claims=n_claims,
            reason=reason,
            settings_hash=settings_hash,
            cacheable=status == "ok" or self._deterministic_missing(failures),
        )
        self.label_cache.put(key, label)
        return label

    @staticmethod
    def _deterministic_missing(failures: Sequence[str]) -> bool:
        """Пропуски без сети (нет вопросов/утверждений) кэшируются; сбои —
        нет: при возобновлении они должны быть пересчитаны (H9-D1a)."""
        deterministic = {"no questions generated", "no verifiable claims"}
        return all(any(token in failure for token in deterministic) for failure in failures)

    def _questions(
        self, doc_id: str, document: str, settings_hash: str
    ) -> list[str]:
        key = self.question_cache.key(settings_hash, doc_id, document)
        cached = self.question_cache.get(key)
        if cached is not None:
            return cached
        keyphrases = self._generate(
            self.extract_keyphrases, self._string_input(document)
        )
        questions = self._generate(
            self.generate_questions,
            self._question_input(document, list(keyphrases.keyphrases)),
        )
        result = list(questions.questions)
        self.question_cache.put(key, result)
        return result

    def _summarization_score(self, questions: list[str], candidate: str) -> float:
        answers = self._generate(
            self.generate_answers, self._answer_input(candidate, questions)
        )
        values = list(answers.answers)
        if not values:
            raise JudgeError("judge returned no answers")
        return sum(1 for answer in values if str(answer).strip().lower() == "1") / len(
            values
        )

    def _factual_correctness(
        self, document: str, candidate: str
    ) -> tuple[float, int]:
        claims = self._generate(
            self.claim_decomposition,
            self._claim_input(candidate),
            max_tokens=self.settings.claim_budget(),
            reasoning_effort=self.settings.claim_effort(),
        )
        claim_list = list(claims.claims)
        if not claim_list:
            raise JudgeError("no verifiable claims")
        verdicts = self._generate(
            self.nli_prompt, self._nli_input(document, claim_list)
        )
        statement_list = list(verdicts.statements)
        if len(statement_list) != len(claim_list):
            raise JudgeError(
                f"NLI mismatch: {len(statement_list)} verdicts for {len(claim_list)} claims"
            )
        supported = sum(1 for item in statement_list if bool(item.verdict))
        return supported / len(claim_list), len(claim_list)

    def _generate(
        self,
        prompt: Any,
        prompt_input: Any,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> Any:
        """Рендер Ragas-промпта, вызов судьи, парсинг по схеме (H9-D1a).

        Парсинг повторяет Ragas 0.4.4: ``extract_json`` (ragas.prompt.utils) и
        валидация по выходной pydantic-схеме промпта. Ошибки парсинга
        регенерируются один раз (ограниченные повторы); сетевые повторы —
        внутри ``ChatClient.complete``. ``max_tokens``/``reasoning_effort`` —
        лимит и усилие конкретного шага.
        """
        from ragas.prompt.utils import extract_json

        text = prompt.to_string(prompt_input)
        last_failure: JudgeParseFailure | None = None
        for _ in range(2):
            raw = self.client.complete(
                text, max_tokens=max_tokens, reasoning_effort=reasoning_effort
            )
            try:
                return prompt.output_model.model_validate_json(extract_json(raw))
            except Exception as error:
                last_failure = JudgeParseFailure(f"{type(error).__name__}")
        raise last_failure  # type: ignore[misc]

    # input-model builders for the pinned Ragas prompts (kept local to avoid
    # importing ragas' pydantic models at module import time)
    def _string_input(self, text: str) -> Any:
        return self.extract_keyphrases.input_model(text=text)

    def _question_input(self, text: str, keyphrases: list[str]) -> Any:
        return self.generate_questions.input_model(text=text, keyphrases=keyphrases)

    def _answer_input(self, summary: str, questions: list[str]) -> Any:
        return self.generate_answers.input_model(summary=summary, questions=questions)

    def _claim_input(self, response: str) -> Any:
        return self.claim_decomposition.input_model(response=response)

    def _nli_input(self, context: str, statements: list[str]) -> Any:
        return self.nli_prompt.input_model(context=context, statements=statements)


def make_labeler(
    settings: JudgeSettings,
    *,
    cache_dir: str | os.PathLike[str],
    judge_name: str,
    client_factory: Callable[[JudgeSettings], ChatClient] | None = None,
) -> H9Labeler:
    """Собрать разметчик: клиент, промпты Ragas, кэши (H9-D1a)."""
    prompts = load_ragas_prompts(
        settings.atomicity, settings.coverage, settings.language
    )
    bundle, identity = prompts[:5], prompts[5]
    settings = JudgeSettings(
        **{**asdict(settings), "prompts_hash": settings.prompts_hash or identity}
    )
    client = (
        client_factory(settings) if client_factory is not None else ChatClient(settings)
    )
    cache_root = Path(cache_dir)
    return H9Labeler(
        settings,
        client,
        tuple(bundle),
        LabelCache(cache_root / "labels", judge_name),
        QuestionCache(cache_root / "questions"),
    )
