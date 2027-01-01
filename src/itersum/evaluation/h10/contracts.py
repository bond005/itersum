"""H10-D5a/D6a: model table, config IDs and manifest validation.

Ревизии и лимиты — из таблицы D5a (H10-execution.md); расхождение с манифестом
блокирует запуск. Конфигурация — строка ``model:layer:mode`` с ключом модели
из таблицы. Валидация манифеста отклоняет неизвестные поля, несовместимые
ревизии, незаданные лимиты бюджета и неутверждённый внешний расход до любых
вызовов. Слой 1 — выход первого блока; слой вложений 0 исключён.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from itersum.evaluation.h10.errors import InvalidInputError

SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
GIT_PATTERN = re.compile(r"^[0-9a-f]{40}(?:[0-9a-f]{24})?$")

PHASES = ("smoke", "pilot", "main")
LANGUAGES = ("en", "ru")
MODES_MODERN = ("full", "window", "prefix")
MODES_LEGACY = ("window",)

MANIFEST_FIELDS = frozenset(
    {
        "schema",
        "run_id",
        "phase",
        "seed",
        "cutoff_utc",
        "git_commit",
        "patch_sha256",
        "lock_sha256",
        "protocol_sha256",
        "prompts_sha256",
        "source_registry_sha256",
        "split_sha256",
        "models",
        "software",
        "hardware",
        "budget",
        "approval",
        "analysis",
        "artifacts",
    }
)
MODEL_FIELDS = frozenset(
    {
        "role",
        "family",
        "id",
        "provider",
        "base_url",
        "context_cap",
        "output_cap",
        "price",
        "revision",
        "tokenizer_id",
        "tokenizer_revision",
        "chat_template_sha256",
        "weights_sha256",
        "api_version_id",
        "precision",
        "decoding",
        "reasoning_mode",
        "date",
    }
)
BUDGET_FIELDS = frozenset(
    {
        "currency",
        "ceiling",
        "input_token_cap",
        "output_token_cap",
        "gpu_hours",
        "reader_hours",
        "memory_cap",
        "latency_cap",
        "concurrency",
    }
)
APPROVAL_FIELDS = frozenset({"owners", "date", "permitted", "protocol_digest", "authorization"})
ANALYSIS_FIELDS = frozenset(
    {
        "languages",
        "tasks",
        "boundaries",
        "eligibility",
        "delta",
        "epsilon",
        "models",
        "modes",
        "tie",
        "resamples",
        "reduced",
        "planned_groups",
        "reserved_topics",
        "reserved_family",
    }
)
ARTIFACT_FIELDS = frozenset({"path", "type", "count", "hash", "parent_hashes", "stage", "status"})


@dataclass(frozen=True)
class ModelSpec:
    """Строка таблицы D5a: ревизия, языки, диапазон слоёв, лимит, современность."""

    key: str
    model_id: str
    revision: str
    languages: tuple[str, ...]
    layers: tuple[int, int]
    limit: int
    fixed: tuple[int, ...]
    modern: bool


MODELS: dict[str, ModelSpec] = {
    "gte": ModelSpec(
        key="gte",
        model_id="Alibaba-NLP/gte-multilingual-base",
        revision="9bbca17d9273fd0d03d5725c7a4b0f6b45142062",
        languages=("en", "ru"),
        layers=(1, 12),
        limit=8192,
        fixed=(),
        modern=True,
    ),
    "bge": ModelSpec(
        key="bge",
        model_id="BAAI/bge-m3",
        revision="5617a9f61b028005a4858fdac845db406aefb181",
        languages=("en", "ru"),
        layers=(1, 24),
        limit=8192,
        fixed=(),
        modern=True,
    ),
    "mbert": ModelSpec(
        key="mbert",
        model_id="bert-base-multilingual-cased",
        revision="3f076fdb1ab68d5b2880cb87a0886f315b8146f8",
        languages=("en", "ru"),
        layers=(1, 12),
        limit=512,
        fixed=(6, 9),
        modern=False,
    ),
    "xlmr": ModelSpec(
        key="xlmr",
        model_id="FacebookAI/xlm-roberta-base",
        revision="e73636d4f797dec63c3081bb6ed5c7b0bb3f2089",
        languages=("en", "ru"),
        layers=(1, 12),
        limit=512,
        fixed=(6,),
        modern=False,
    ),
    "mnli": ModelSpec(
        key="mnli",
        model_id="FacebookAI/roberta-large-mnli",
        revision="2a8f12d27941090092df78e4ba6f0928eb5eac98",
        languages=("en",),
        layers=(1, 24),
        limit=512,
        fixed=(19,),
        modern=False,
    ),
    "rosberta": ModelSpec(
        key="rosberta",
        model_id="ai-forever/ru-en-RoSBERTa",
        revision="89fb1651989adbb1cfcfdedafd7d102951ad0555",
        languages=("ru",),
        layers=(1, 24),
        limit=512,
        fixed=(20,),
        modern=False,
    ),
}

MODEL_BY_ID: dict[str, ModelSpec] = {spec.model_id: spec for spec in MODELS.values()}


@dataclass(frozen=True)
class ConfigRef:
    """Распакованная конфигурация ``model:layer:mode`` из таблицы D5a."""

    key: str
    model_id: str
    revision: str
    layer: int
    mode: str
    languages: tuple[str, ...]
    modern: bool


def parse_config(text: str) -> ConfigRef:
    """Разобрать ``model:layer:mode``; отклонения — InvalidInputError."""
    parts = text.split(":")
    if len(parts) != 3:
        raise InvalidInputError(f"invalid config id {text!r}: expected model:layer:mode")
    key, layer_text, mode = parts
    spec = MODELS.get(key)
    if spec is None:
        raise InvalidInputError(f"unknown model {key!r} in config {text!r} (H10-D5a)")
    try:
        layer = int(layer_text)
    except ValueError as exc:
        raise InvalidInputError(f"non-integer layer {layer_text!r} in config {text!r}") from exc
    low, high = spec.layers
    if not low <= layer <= high:
        raise InvalidInputError(f"layer {layer} outside {low}..{high} for {key} (H10-D5a)")
    allowed = MODES_MODERN if spec.modern else MODES_LEGACY
    if mode not in allowed:
        raise InvalidInputError(f"mode {mode!r} invalid for {key} (allowed: {allowed})")
    return ConfigRef(
        key=key,
        model_id=spec.model_id,
        revision=spec.revision,
        layer=layer,
        mode=mode,
        languages=spec.languages,
        modern=spec.modern,
    )


def config_id(ref: ConfigRef) -> str:
    """Строковый идентификатор конфигурации ``key:layer:mode``."""
    return f"{ref.key}:{ref.layer}:{ref.mode}"


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _is_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value)


def _positive_int(value: Any) -> bool:
    return _is_int(value) and value > 0


def _non_negative_number(value: Any) -> bool:
    return _is_number(value) and value >= 0


def _positive_number(value: Any) -> bool:
    return _is_number(value) and value > 0


def _check_models(value: Any, data: Mapping[str, Any], problems: list[str]) -> None:
    if not isinstance(value, list):
        problems.append("models must be a list")
        return
    budget = data.get("budget")
    ceiling = budget.get("ceiling") if isinstance(budget, dict) else None
    approval = data.get("approval")
    authorization = approval.get("authorization") if isinstance(approval, dict) else ""
    permitted = approval.get("permitted") if isinstance(approval, dict) else []
    for index, entry in enumerate(value):
        label = f"models[{index}]"
        if not isinstance(entry, dict):
            problems.append(f"{label}: not a JSON object")
            continue
        unknown = sorted(set(entry) - MODEL_FIELDS)
        if unknown:
            problems.append(f"{label}: unknown fields {unknown}")
        for field in ("role", "family", "id", "provider"):
            if not _is_text(entry.get(field)):
                problems.append(f"{label}: missing {field}")
        for field in ("context_cap", "output_cap"):
            if not _positive_int(entry.get(field)):
                problems.append(f"{label}: missing positive {field}")
        price = entry.get("price")
        if not _non_negative_number(price):
            problems.append(f"{label}: invalid price {price!r}")
        if entry.get("tokenizer_id") is not None and not _is_text(entry.get("tokenizer_id")):
            problems.append(f"{label}: invalid tokenizer_id {entry.get('tokenizer_id')!r}")
        if entry.get("base_url") is not None and not _is_text(entry.get("base_url")):
            problems.append(f"{label}: invalid base_url {entry.get('base_url')!r}")
        model_id = entry.get("id")
        spec = MODEL_BY_ID.get(model_id) if isinstance(model_id, str) else None
        if spec is not None:
            revision = entry.get("revision")
            if revision != spec.revision:
                problems.append(
                    f"{label}: incompatible revision for {spec.model_id}: "
                    f"got {revision!r}, expected {spec.revision!r}"
                )
        if _positive_number(price):
            ceiling_ok = _positive_number(ceiling)
            approved = _is_text(authorization) and isinstance(permitted, list) and permitted
            if not ceiling_ok or not approved:
                problems.append(
                    f"{label}: unapproved external expenditure: model {model_id!r} "
                    "has price above zero but budget ceiling or approval is missing (H10-D6a)"
                )


def _check_budget(value: Any, problems: list[str]) -> None:
    if not isinstance(value, dict):
        problems.append("budget must be a JSON object")
        return
    unknown = sorted(set(value) - BUDGET_FIELDS)
    if unknown:
        problems.append(f"budget: unknown fields {unknown}")
    for field in ("input_token_cap", "output_token_cap"):
        if not _positive_int(value.get(field)):
            problems.append(f"missing budget cap: {field}")
    if not _is_text(value.get("currency")):
        problems.append("budget: missing currency")
    ceiling = value.get("ceiling")
    if not _non_negative_number(ceiling):
        problems.append("budget: missing non-negative ceiling")
    for field in ("gpu_hours", "reader_hours"):
        entry = value.get(field)
        if entry is not None and not _non_negative_number(entry):
            problems.append(f"budget: invalid {field} {entry!r}")
        if field not in value:
            problems.append(f"missing budget cap: {field}")
    for field in ("memory_cap", "latency_cap"):
        entry = value.get(field)
        if entry is not None and not _positive_number(entry):
            problems.append(f"budget: invalid {field} {entry!r}")
        if field not in value:
            problems.append(f"missing budget cap: {field}")
    if not _positive_int(value.get("concurrency")):
        problems.append("budget: missing positive concurrency")


def _check_approval(value: Any, problems: list[str]) -> None:
    if not isinstance(value, dict):
        problems.append("approval must be a JSON object")
        return
    unknown = sorted(set(value) - APPROVAL_FIELDS)
    if unknown:
        problems.append(f"approval: unknown fields {unknown}")
    owners = value.get("owners")
    if not isinstance(owners, list) or not owners or not all(_is_text(x) for x in owners):
        problems.append("approval: missing owners")
    if not _is_text(value.get("date")):
        problems.append("approval: missing date")
    permitted = value.get("permitted")
    if not isinstance(permitted, list) or not all(isinstance(x, str) for x in permitted):
        problems.append("approval: invalid permitted operations")
    if not isinstance(value.get("authorization"), str):
        problems.append("approval: missing authorization")
    digest = value.get("protocol_digest")
    if not isinstance(digest, str) or not SHA256_PATTERN.match(digest):
        problems.append("approval: invalid protocol_digest")


def _check_analysis(value: Any, problems: list[str]) -> None:
    if not isinstance(value, dict):
        problems.append("analysis must be a JSON object")
        return
    unknown = sorted(set(value) - ANALYSIS_FIELDS)
    if unknown:
        problems.append(f"analysis: unknown fields {unknown}")
    languages = value.get("languages")
    if (
        not isinstance(languages, list)
        or not languages
        or not all(language in LANGUAGES for language in languages)
    ):
        problems.append("analysis: invalid languages")
    tasks = value.get("tasks")
    if not isinstance(tasks, list) or not tasks or not all(_is_text(x) for x in tasks):
        problems.append("analysis: invalid tasks")
    boundaries = value.get("boundaries")
    if (
        not isinstance(boundaries, list)
        or not boundaries
        or not all(_positive_int(x) for x in boundaries)
        or list(boundaries) != sorted(boundaries)
    ):
        problems.append("analysis: invalid boundaries")
    if not _is_text(value.get("eligibility")):
        problems.append("analysis: missing eligibility")
    for field in ("delta", "epsilon"):
        if not _is_number(value.get(field)):
            problems.append(f"analysis: invalid {field}")
    models = value.get("models")
    if not isinstance(models, list) or not models:
        problems.append("analysis: missing models")
    else:
        for text in models:
            if not isinstance(text, str):
                problems.append(f"analysis: invalid model entry {text!r}")
                continue
            try:
                parse_config(text)
            except InvalidInputError as exc:
                problems.append(f"analysis models: {exc}")
    modes = value.get("modes")
    if (
        not isinstance(modes, list)
        or not modes
        or not all(mode in MODES_MODERN for mode in modes)
    ):
        problems.append("analysis: invalid modes")
    if not _is_text(value.get("tie")):
        problems.append("analysis: missing tie rule")
    if not _positive_int(value.get("resamples")):
        problems.append("analysis: invalid resamples")
    if value.get("reduced") is not None and value.get("reduced") is not False:
        problems.append("analysis: reduced mode is not allowed for production runs (H10-D6a)")


def _check_artifacts(value: Any, problems: list[str]) -> None:
    if not isinstance(value, list):
        problems.append("artifacts must be a list")
        return
    for index, entry in enumerate(value):
        label = f"artifacts[{index}]"
        if not isinstance(entry, dict):
            problems.append(f"{label}: not a JSON object")
            continue
        unknown = sorted(set(entry) - ARTIFACT_FIELDS)
        if unknown:
            problems.append(f"{label}: unknown fields {unknown}")
        for field in ("path", "type"):
            if not _is_text(entry.get(field)):
                problems.append(f"{label}: missing {field}")


def manifest_problems(data: Mapping[str, Any]) -> list[str]:
    """Все нарушения контракта манифеста; пустой список — манифест корректен."""
    problems: list[str] = []
    unknown = sorted(set(data) - MANIFEST_FIELDS)
    if unknown:
        problems.append(f"unknown manifest fields: {', '.join(unknown)}")
    for field in sorted(MANIFEST_FIELDS):
        if field not in data:
            problems.append(f"missing manifest field: {field}")
    if data.get("schema") != "H10.1":
        problems.append(f"unsupported schema {data.get('schema')!r}")
    phase = data.get("phase")
    if phase not in PHASES:
        problems.append(f"invalid phase {phase!r}")
    if not _is_int(data.get("seed")):
        problems.append(f"invalid seed {data.get('seed')!r}")
    if not _is_text(data.get("cutoff_utc")):
        problems.append("invalid cutoff_utc")
    if not isinstance(data.get("git_commit"), str) or not GIT_PATTERN.match(data["git_commit"]):
        problems.append(f"invalid git_commit {data.get('git_commit')!r}")
    for field in (
        "patch_sha256",
        "lock_sha256",
        "protocol_sha256",
        "prompts_sha256",
        "source_registry_sha256",
    ):
        value = data.get(field)
        if not isinstance(value, str) or not SHA256_PATTERN.match(value):
            problems.append(f"invalid {field} {value!r}")
    split_hash = data.get("split_sha256")
    if split_hash is not None and (
        not isinstance(split_hash, str) or not SHA256_PATTERN.match(split_hash)
    ):
        problems.append(f"invalid split_sha256 {split_hash!r}")
    _check_models(data.get("models"), data, problems)
    for field in ("software", "hardware"):
        if not isinstance(data.get(field), dict):
            problems.append(f"{field} must be a JSON object")
    _check_budget(data.get("budget"), problems)
    _check_approval(data.get("approval"), problems)
    _check_analysis(data.get("analysis"), problems)
    _check_artifacts(data.get("artifacts"), problems)
    return problems


def validate_manifest(data: Mapping[str, Any]) -> None:
    """Отклонить манифест со списком всех нарушений (H10-D6a check)."""
    problems = manifest_problems(data)
    if problems:
        raise InvalidInputError("; ".join(problems))
