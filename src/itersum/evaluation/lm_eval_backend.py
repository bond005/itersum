"""E5: lm-evaluation-harness adapter (spec v1.4 §7.6(5), §9.1).

``ItersumLM`` — адаптер ``IterativeSummarizer`` к LM-интерфейсу
lm-evaluation-harness: только ``generate_until`` (жадное декодирование),
``until`` пост-усечением, ``max_gen_toks`` → ``max_completion_tokens``.
lm-eval импортируется лениво и не входит в зависимости библиотеки.
"""

from __future__ import annotations

import asyncio
import importlib.util
import logging
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, cast

from itersum.api import summarize_async
from itersum.config import SummarizerConfig
from itersum.evaluation.metrics import compute_metrics

_logger = logging.getLogger("itersum.evaluation.lm_eval_backend")

# Ревизия harness, зафиксированная в §7.6 (main, 65a25f43); перепроверяется и
# перезаписывается здесь при первом успешном прогоне.
_PINNED_HARNESS = "65a25f43"

DEFAULT_METRICS = ("rouge-1", "rouge-2", "rouge-l", "bertscore")

# Нижняя граница max_completion_tokens из B1 (config._check_int): штатные
# лимиты задач ниже неё поднимаются в effective_config (E10-D1).
_MIN_COMPLETION_TOKENS = 64

try:
    from lm_eval.api.model import LM as _LMBase
except ImportError:  # pragma: no cover - the base install has no lm-eval
    _LMBase = object


def _load_lm_eval() -> Any:
    if importlib.util.find_spec("lm_eval") is None:
        raise ImportError(
            "ItersumLM requires lm-evaluation-harness (pinned revision "
            f"{_PINNED_HARNESS}, spec v1.4 §7.6): "
            "pip install git+https://github.com/EleutherAI/lm-evaluation-harness.git"
            f"@{_PINNED_HARNESS}"
        )
    import lm_eval

    return lm_eval


def truncate_at_stop(text: str, until: Sequence[str]) -> str:
    """Обрезать текст по первому вхождению любой стоп-последовательности (E5-D2)."""
    cut = len(text)
    for sequence in until:
        if not sequence:
            continue
        position = text.find(sequence)
        if position != -1:
            cut = min(cut, position)
    return text[:cut]


# E10-D1: QA-задачи, чей контекст склеен в doc_to_text как «вопрос<sep>документ».
# Разделители заполняются при заморозке task-YAML'ов трека (EN: LongBench
# multihop; RU: MuLD). Незарегистрированные задачи контекст не делят.
QA_TASK_SEPARATORS: dict[str, str] = {}


def parse_qmsum_context(context: str) -> tuple[str | None, str]:
    """Выделить вопрос из контекста штатной задачи `longbench_qmsum` (E5-D6).

    doc_to_text закреплённой ревизии заканчивает контекст маркером
    ``Query: {{question}}`` и ``Answer:``; поле набора при этом само содержит
    ``Query: …``, поэтому в реальных входах встречается «Query: Query:».
    Ищем ПОСЛЕДНИЙ маркер — только он стоит после стенограммы; усечение
    префикса обязано происходить по тексту без этого хвоста, иначе опорная
    ветка теряет вопрос. Дубликат «Query: » и суффикс ``Answer:`` из вопроса
    удаляются. Без маркера или с пустой стороной возвращает ``(None, context)``.
    """
    return _parse_trailing_query(
        context, marker="\n\nQuery: ", answer_suffixes=("\n\nAnswer:", "\nAnswer:"),
        strip_question_prefix="Query: ",
    )


def parse_longbench_qa_context(context: str) -> tuple[str | None, str]:
    """Вопрос из контекста штатных задач LongBench multihop (E10-D1).

    doc_to_text: инструкция, пассажи, затем ``Question: {{question}}`` и
    ``Answer:``. Поле набора уже содержит префикс «Question: », поэтому в
    реальных входах встречается «Question: Question:». Берётся последнее
    вхождение маркера, дубликат префикса и суффикс ``Answer:`` удаляются.
    """
    return _parse_trailing_query(
        context,
        marker="\n\nQuestion: ",
        answer_suffixes=("\nAnswer:",),
        strip_question_prefix="Question: ",
    )


def parse_libra_context(context: str) -> tuple[str | None, str]:
    """Вопрос из контекста локальных задач LIBRA (E10-D1).

    doc_to_text: ``{{context}}\n\nВопрос: {{input}}\nОтвет:`` — вопрос стоит
    в конце, маркер ``\n\nВопрос: `` однозначен.
    """
    return _parse_trailing_query(
        context, marker="\n\nВопрос: ", answer_suffixes=("\nОтвет:",)
    )


def _parse_trailing_query(
    context: str,
    *,
    marker: str,
    answer_suffixes: tuple[str, ...],
    strip_question_prefix: str = "",
) -> tuple[str | None, str]:
    """Общий разбор «документ + вопрос в конце» (E5-D6, E10-D1)."""
    position = context.rfind(marker)
    if position == -1:
        return None, context
    document = context[:position]
    tail = context[position + len(marker):]
    if strip_question_prefix and tail.startswith(strip_question_prefix):
        tail = tail[len(strip_question_prefix):]
    for suffix in answer_suffixes:
        if tail.endswith(suffix):
            tail = tail[: -len(suffix)]
            break
    question = tail.strip()
    if not question or not document.strip():
        return None, context
    return question, document


# E5-D6/E10-D1: зарегистрированные обработчики контекста задач. Вызываются
# раньше QA_TASK_SEPARATORS; возвращают (вопрос | None, документ). Ключи —
# плоские имена задач закреплённой ревизии harness.
QA_TASK_PARSERS: dict[str, Callable[[str], tuple[str | None, str]]] = {
    "longbench_qmsum": parse_qmsum_context,
    "longbench_2wikimqa": parse_longbench_qa_context,
    "longbench_hotpotqa": parse_longbench_qa_context,
    "longbench_musique": parse_longbench_qa_context,
    "ru_2wikimultihopqa": parse_libra_context,
    "librusec_mhqa": parse_libra_context,
}


def split_qa_context(context: str, separator: str) -> tuple[str | None, str]:
    """Разделить контекст QA-запроса на (вопрос, документ) (E10-D1).

    При отсутствии разделителя или пустой стороне возвращает
    ``(None, context)`` — движок отработает в прежнем (саммаризационном)
    режиме.
    """
    parts = context.split(separator, 1)
    if len(parts) != 2:
        return None, context
    question, document = parts
    if not question.strip() or not document.strip():
        return None, context
    return question.strip(), document


def effective_config(config: SummarizerConfig, max_gen_toks: int | None) -> SummarizerConfig:
    """Жадная конфигурация harness-прогона (E5-D2): N=1, температура 0.0.

    ``max_gen_toks`` ниже допустимого минимума конфигурации (64, B1) —
    например, штатные 32 у LongBench multihop — поднимается до минимума;
    отклонение фиксируется в E10.
    """
    completion = config.max_completion_tokens if max_gen_toks is None else max_gen_toks
    completion = max(completion, _MIN_COMPLETION_TOKENS)
    return replace(
        config,
        max_completion_tokens=completion,
        n_candidates=1,
        n_candidates_final=1,
        sampling_temperatures=(0.0,),
        trace=False,
    )


@dataclass(frozen=True)
class PostprocessResult:
    """Метрики ``ours.*`` по задачам и счётчики пропущенных примеров (E5-D5)."""

    metrics: dict[str, dict[str, float]]
    skipped: dict[str, int]


def postprocess_samples(
    samples: Mapping[str, Sequence[Mapping[str, Any]]],
    lang: str = "auto",
    metrics: Sequence[str] = DEFAULT_METRICS,
    cache_dir: str | os.PathLike[str] | None = None,
) -> PostprocessResult:
    """Сосчитать метрики E2 по выборкам harness рядом со штатными (E5-D5).

    Штатные метрики задач не трогаются; наши числа живут под отдельным
    пространством имён и никогда не усредняются с родными ROUGE-реализациями.
    Пустые предсказания/эталоны считаются пропущенными, а не падают.
    """
    metric_names = tuple(metrics)
    result: dict[str, dict[str, float]] = {}
    skipped: dict[str, int] = {}
    for task, task_samples in samples.items():
        candidates: list[str] = []
        references: list[str] = []
        missing = 0
        for sample in task_samples:
            target = sample.get("target")
            if isinstance(target, (list, tuple)):
                if not target:
                    missing += 1
                    continue
                reference = str(target[0])
            elif isinstance(target, str):
                reference = target
            else:
                missing += 1
                continue
            responses = sample.get("resps") or []
            if not responses or not responses[0]:
                missing += 1
                continue
            candidate = str(responses[0][0])
            if not candidate:
                missing += 1
                continue
            candidates.append(candidate)
            references.append(reference)
        if not candidates:
            skipped[task] = missing
            continue
        task_metrics = compute_metrics(
            candidates, references, lang, metric_names, cache_dir=cache_dir
        )
        result[task] = {name: cast(float, task_metrics[name]) for name in metric_names}
        if missing:
            skipped[task] = missing
    return PostprocessResult(metrics=result, skipped=skipped)


class ItersumLM(_LMBase):  # type: ignore[misc]
    """Адаптер IterativeSummarizer к LM-интерфейсу lm-evaluation-harness (E5).

    Реализует только ``generate_until``; ``loglikelihood`` и
    ``loglikelihood_rolling`` не поддерживаются (оценка только генерацией).
    """

    def __init__(
        self,
        config: SummarizerConfig,
        task_configs: Mapping[str, SummarizerConfig] | None = None,
        model_name: str = "itersum",
    ) -> None:
        super().__init__()
        self._config = config
        self._task_configs = dict(task_configs or {})
        self.model_name = model_name

    @staticmethod
    def _parse_request(request: Any) -> tuple[str, int | None, list[str], str]:
        arguments = request.args
        context = str(arguments[0])
        gen_kwargs: dict[str, Any] = {}
        if len(arguments) > 1 and isinstance(arguments[1], dict):
            gen_kwargs = dict(arguments[1])
        elif len(arguments) > 1:
            gen_kwargs["until"] = arguments[1]
        max_gen_toks = gen_kwargs.get("max_gen_toks")
        until = list(gen_kwargs.get("until") or [])
        task_name = str(getattr(request, "task_name", ""))
        return context, max_gen_toks, until, task_name

    async def _generate_one(
        self, context: str, max_gen_toks: int | None, until: Sequence[str], task_name: str
    ) -> str:
        base = self._task_configs.get(task_name, self._config)
        config = effective_config(base, max_gen_toks)
        question: str | None = None
        text = context
        parser = QA_TASK_PARSERS.get(task_name)
        if parser is not None:
            question, text = parser(context)
        else:
            separator = QA_TASK_SEPARATORS.get(task_name)
            if separator is not None:
                question, text = split_qa_context(context, separator)
        try:
            result = await summarize_async(text, config, question=question)
        except Exception as exc:  # noqa: BLE001 - сбой документа не должен ронять прогон
            _logger.warning("generate_until: document failed (%s); returning empty", exc)
            return ""
        return truncate_at_stop(result.text, until)

    async def _generate_all(
        self, parsed: Sequence[tuple[str, int | None, list[str], str]]
    ) -> list[str]:
        results = await asyncio.gather(
            *[
                self._generate_one(context, max_gen_toks, until, task_name)
                for context, max_gen_toks, until, task_name in parsed
            ]
        )
        return list(results)

    def generate_until(self, requests: Sequence[Any], disable_tqdm: bool = False) -> list[str]:
        """Сгенерировать саммари для каждого контекста (жадный режим, E5)."""
        parsed = [self._parse_request(request) for request in requests]
        return asyncio.run(self._generate_all(parsed))

    def loglikelihood(self, requests: Sequence[Any], disable_tqdm: bool = False) -> list[Any]:
        raise NotImplementedError("ItersumLM is generation-only (E5): loglikelihood")

    def loglikelihood_rolling(
        self, requests: Sequence[Any], disable_tqdm: bool = False
    ) -> list[Any]:
        raise NotImplementedError("ItersumLM is generation-only (E5): loglikelihood_rolling")
