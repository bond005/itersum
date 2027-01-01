"""H10-D6a milestone 2–4: ``run --stage`` dispatch, resume and live gating.

Разрешает артефакты манифеста, строит бюджет по лимитам и ценам моделей,
собирает провайдеров по ролям и вызывает этапы. По умолчанию офлайн: этапы,
которым нужны провайдеры, принимают фабрику (тесты и дым); ``--live`` строит
живые адаптеры из ``models[]`` манифеста (веха 4: ``live.build_live_provider``,
учётные данные только из окружения) либо берёт подстановку из ``LIVE_ADAPTERS``
для тестов, и требует утверждённого манифеста — иначе код 3 до любого вызова.
Состояние прогона хранит хеш манифеста по этапу: изменение входа без новой
ревизии — нарушение целостности (код 4).
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from itersum.evaluation.h10.canonical import sha256_hex
from itersum.evaluation.h10.contracts import validate_manifest
from itersum.evaluation.h10.errors import IntegrityError, InvalidInputError
from itersum.evaluation.h10.logs import EventLog
from itersum.evaluation.h10.providers import TokenBudget
from itersum.evaluation.h10.stages import (
    run_aggregate,
    run_compare,
    run_generate,
    run_review,
    run_sources,
    run_split,
    run_translate,
)
from itersum.evaluation.h10.stages_score import run_score

STAGE_NAMES = (
    "sources",
    "split",
    "generate",
    "translate",
    "compare",
    "review",
    "aggregate",
    "score",
    "trial",
    "validate",
    "freeze",
    "test",
    "export",
    "verify",
)
LIVE_ADAPTERS: dict[str, Any] = {}
BIN_BUDGETS = (1024, 2048, 4096, 8192, 12288)
STATE_FILE = "state.json"


def resolve_artifacts(manifest: Mapping[str, Any], base_dir: Path) -> dict[str, Path]:
    """Артефакты манифеста по типу; дубли и отсутствие — InvalidInputError."""
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, list):
        raise InvalidInputError("manifest has no artifacts list")
    resolved: dict[str, Path] = {}
    for entry in artifacts:
        if not isinstance(entry, dict):
            raise InvalidInputError(f"invalid artifact entry {entry!r}")
        path = entry.get("path")
        kind = entry.get("type")
        if not isinstance(path, str) or not isinstance(kind, str):
            raise InvalidInputError(f"invalid artifact entry {entry!r}")
        if kind in resolved:
            raise InvalidInputError(f"multiple artifacts of type {kind!r}")
        resolved[kind] = base_dir / path
    return resolved


def bin_budgets(analysis: Mapping[str, Any]) -> dict[str, int]:
    """Метки корзин по границам → фиксированные бюджеты вывода D6a."""
    boundaries = analysis.get("boundaries")
    if not isinstance(boundaries, list) or len(boundaries) != len(BIN_BUDGETS):
        raise InvalidInputError(
            f"analysis boundaries must have {len(BIN_BUDGETS)} values (H10-D6a)"
        )
    labels: list[str] = []
    previous = 0
    for boundary in boundaries:
        if not isinstance(boundary, int) or isinstance(boundary, bool) or boundary <= previous:
            raise InvalidInputError(f"invalid boundaries {boundaries!r}")
        labels.append(f"{previous + 1}-{boundary}")
        previous = boundary
    return dict(zip(labels, BIN_BUDGETS, strict=True))


def _build_budget(manifest: Mapping[str, Any], models: list[dict[str, Any]]) -> TokenBudget:
    budget = manifest["budget"]
    price = max(
        (float(entry.get("price", 0.0)) for entry in models),
        default=0.0,
    )
    return TokenBudget(
        ceiling=float(budget["ceiling"]),
        input_cap=int(budget["input_token_cap"]),
        output_cap=int(budget["output_token_cap"]),
        price_per_million=price,
    )


def _models_for_role(manifest: Mapping[str, Any], role: str) -> list[dict[str, Any]]:
    models = manifest.get("models")
    if not isinstance(models, list):
        raise InvalidInputError("manifest has no models list")
    return [entry for entry in models if isinstance(entry, dict) and entry.get("role") == role]


def _providers(
    manifest: Mapping[str, Any],
    role: str,
    *,
    live: bool,
    factory: Callable[[dict[str, Any]], Any] | None,
    artifacts: Mapping[str, Path],
) -> dict[str, Any]:
    models = _models_for_role(manifest, role)
    if not models:
        raise InvalidInputError(f"manifest has no models with role {role!r}")
    providers: dict[str, Any] = {}
    for entry in models:
        family = str(entry["family"])
        if live:
            adapter = LIVE_ADAPTERS.get(str(entry["id"]))
            if adapter is None:
                from itersum.evaluation.h10.live import build_live_provider

                adapter = build_live_provider(
                    entry,
                    env=os.environ,
                    template_path=artifacts.get(f"chat_template_{family}"),
                )
            providers[family] = adapter
        else:
            if factory is None:
                raise InvalidInputError(
                    f"offline stage needs a provider factory for role {role!r} "
                    "(inject fakes for tests; live adapters require --live)"
                )
            providers[family] = factory(entry)
    return providers


def _load_prompts(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise InvalidInputError(f"cannot read prompts {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise InvalidInputError(f"prompts {path} is not a JSON object")
    return data


def _check_state(base_dir: Path, stage: str, manifest_sha: str, resume: bool) -> None:
    state_path = base_dir / STATE_FILE
    if not state_path.exists():
        return
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise IntegrityError(f"corrupted run state {state_path}: {exc}") from exc
    recorded = state.get(stage) if isinstance(state, dict) else None
    if recorded is not None and recorded != manifest_sha:
        raise IntegrityError(
            f"manifest changed since the {stage} run ({recorded[:12]}… != "
            f"{manifest_sha[:12]}…); a new revision is required (H10-D6a)"
        )
    del resume  # идемпотентность этапов даёт пропуск корректных записей


def _score_factory(live: bool, adapter_factory: Any) -> Any:
    """Фабрика адаптеров этапа score: фейки офлайн, реальные энкодеры при --live.

    ``--live`` у score — это локальные веса D5a (офлайн-кэш HF, без сетевых
    вызовов); живых провайдеров у этапа нет (H10-d6a-scoring).
    """
    from itersum.evaluation.h10.encoders import FakeAdapterFactory, load_handle

    if not live:
        return adapter_factory if adapter_factory is not None else FakeAdapterFactory()

    class RealAdapterFactory:
        def handle(self, key: str) -> Any:
            return load_handle(key)

    return RealAdapterFactory()


def tokenizer_for(model_key: str, loader: Any = None) -> Any:
    """Ленивый D5a-счётчик токенов по ключу модели (с обрамлением).

    Считает ``content + specials`` токенизатором закреплённой ревизии;
    ошибка при отсутствии ``itersum[eval]`` называет extra. ``loader`` — для
    подмены в офлайн-тестах. Используется этапом score; generate/translate
    перейдут на него с живыми адаптерами (веха 4) — заглушка
    ``tokenizer_id="chars"`` остаётся до тех пор.
    """
    from itersum.evaluation.h10.encoders import load_tokenizer
    from itersum.evaluation.windows import safe_token_ids

    tokenizer = load_tokenizer(model_key) if loader is None else loader(model_key)
    builder = getattr(tokenizer, "build_inputs_with_special_tokens", None)
    if builder is not None:
        specials = len(builder([]))
    else:
        specials = len(list(tokenizer.encode("", add_special_tokens=True)))

    def count(text: str) -> int:
        return len(safe_token_ids(tokenizer, text)) + int(specials)

    return count


def _record_state(base_dir: Path, stage: str, manifest_sha: str) -> None:
    state_path = base_dir / STATE_FILE
    state: dict[str, Any] = {}
    if state_path.exists():
        try:
            loaded = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise IntegrityError(f"corrupted run state {state_path}: {exc}") from exc
        if isinstance(loaded, dict):
            state = loaded
    state[stage] = manifest_sha
    tmp = state_path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(state, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    tmp.replace(state_path)


def run_stage(
    manifest: Mapping[str, Any],
    manifest_path: Path,
    stage: str,
    *,
    resume: bool = False,
    live: bool = False,
    provider_factory: Callable[[dict[str, Any]], Any] | None = None,
    adapter_factory: Any = None,
    sleep: Callable[[float], None] | None = None,
    clock: Callable[[], float] | None = None,
) -> int:
    """Выполнить один этап D6a; код выхода 0, ошибки — H10Error."""
    validate_manifest(manifest)
    if stage not in STAGE_NAMES:
        raise InvalidInputError(
            f"unknown stage {stage!r}; expected one of {', '.join(STAGE_NAMES)}"
        )
    base_dir = manifest_path.parent
    run_id = str(manifest["run_id"])
    manifest_sha = sha256_hex(manifest_path.read_bytes())
    _check_state(base_dir, stage, manifest_sha, resume)
    events = EventLog(base_dir, run_id=run_id, stage=stage, clock=clock)
    events.event("start", mode="live" if live else "offline", resume=resume)
    artifacts = resolve_artifacts(manifest, base_dir)
    analysis = manifest.get("analysis") or {}

    def tokenizer(text: str) -> int:
        return len(text)

    if stage == "sources":
        run_sources(
            artifacts.get("register", base_dir / "register.jsonl"),
            base_dir,
            run_id=run_id,
            clock=clock,
        )
    elif stage == "split":
        texts_path = artifacts.get("texts")
        run_split(
            artifacts["sources"],
            base_dir,
            run_id=run_id,
            phase=str(manifest["phase"]),
            texts=texts_path if texts_path is not None and texts_path.exists() else None,
            reserved_topics=frozenset(analysis.get("reserved_topics") or []),
            clock=clock,
        )
    elif stage == "generate":
        providers = _providers(
            manifest, "generator", live=live, factory=provider_factory,
            artifacts=artifacts,
        )
        run_generate(
            artifacts["tasks"],
            artifacts["texts"],
            base_dir,
            run_id=run_id,
            providers=providers,
            prompts=_load_prompts(artifacts["prompts"]),
            output_budgets=bin_budgets(analysis),
            budget=_build_budget(manifest, _models_for_role(manifest, "generator")),
            sources=artifacts.get("sources"),
            sleep=sleep,
            clock=clock,
        )
    elif stage == "translate":
        providers = _providers(
            manifest, "translator", live=live, factory=provider_factory,
            artifacts=artifacts,
        )
        families = sorted(providers)
        mapped: dict[str, Any] = {"primary": providers[families[0]]}
        if len(families) > 1:
            mapped["second"] = providers[families[1]]
        run_translate(
            artifacts["tasks"],
            artifacts["texts"],
            artifacts["split"],
            artifacts["sources"],
            base_dir,
            run_id=run_id,
            providers=mapped,
            every_nth=10,
            prompts=_load_prompts(artifacts["prompts"]),
            budget=_build_budget(manifest, _models_for_role(manifest, "translator")),
            sleep=sleep,
            clock=clock,
        )
    elif stage == "compare":
        run_compare(
            artifacts["tasks"],
            artifacts["texts"],
            artifacts["sources"],
            artifacts["links"],
            base_dir,
            run_id=run_id,
            tokenizer=tokenizer,
            clock=clock,
        )
    elif stage == "review":
        providers = _providers(
            manifest, "judge", live=live, factory=provider_factory,
            artifacts=artifacts,
        )
        run_review(
            artifacts["pairs"],
            artifacts["comparisons"],
            artifacts["texts"],
            artifacts["tasks"],
            base_dir,
            run_id=run_id,
            providers=providers,
            prompts=_load_prompts(artifacts["prompts"]),
            budget=_build_budget(manifest, _models_for_role(manifest, "judge")),
            sleep=sleep,
            clock=clock,
        )
    elif stage == "aggregate":
        run_aggregate(
            artifacts["reviews"],
            artifacts["pairs"],
            artifacts["comparisons"],
            base_dir,
            run_id=run_id,
            clock=clock,
        )
    elif stage == "score":
        factory = _score_factory(live, adapter_factory)
        run_score(
            artifacts["pairs"],
            artifacts["texts"],
            artifacts["tasks"],
            base_dir,
            run_id=run_id,
            configs=[str(entry) for entry in analysis.get("models") or []],
            adapter_factory=factory,
        )
    elif stage == "trial":
        if not live:
            raise InvalidInputError("stage 'trial' requires --live (H10-D6a)")
        providers = _providers(
            manifest, "translator", live=live, factory=provider_factory,
            artifacts=artifacts,
        )
        families = sorted(providers)
        if len(families) != 2:
            raise InvalidInputError("trial needs exactly two translator models (H10-D6a)")
        from itersum.evaluation.h10.trial import run_trial

        run_trial(
            tasks=artifacts["tasks"],
            texts=artifacts["texts"],
            split=artifacts["split"],
            sources=artifacts["sources"],
            run_root=base_dir,
            run_id=run_id,
            providers={
                "primary": providers[families[0]],
                "second": providers[families[1]],
            },
            prompts=_load_prompts(artifacts["prompts"]),
            budget=_build_budget(manifest, _models_for_role(manifest, "translator")),
            sleep=sleep,
            clock=clock,
        )
    elif stage in ("validate", "freeze", "test"):
        if live:
            raise InvalidInputError(
                f"stage {stage!r} has no live operations (H10-D6a milestone 4)"
            )
        from itersum.evaluation.h10.stages_final import run_freeze, run_test, run_validate

        selections = sorted(
            artifacts[kind]
            for kind in sorted(artifacts)
            if kind == "selection" or kind.startswith("selection:")
        )
        if not selections:
            raise InvalidInputError(f"stage {stage!r} needs selection artifacts (H10-D6a)")
        if stage == "validate":
            run_validate(
                selections=selections,
                labels=artifacts["labels"],
                pairs=artifacts["pairs"],
                split=artifacts["split"],
                tasks=artifacts["tasks"],
                reviews=artifacts["reviews"],
                agreement=artifacts.get("agreement", base_dir / "agreement.json"),
                comparisons=artifacts["comparisons"],
                attempts=(
                    base_dir / "attempts.jsonl"
                    if (base_dir / "attempts.jsonl").exists()
                    else None
                ),
                run_root=base_dir,
                run_id=run_id,
                clock=clock,
            )
        elif stage == "freeze":
            run_freeze(
                selections=selections,
                split=artifacts["split"],
                labels=artifacts["labels"],
                pairs=artifacts["pairs"],
                tasks=artifacts["tasks"],
                manifest=manifest,
                run_root=base_dir,
                run_id=run_id,
                clock=clock,
            )
        else:
            run_test(
                freeze=base_dir / "freeze.json",
                selections=selections,
                labels=artifacts["labels"],
                pairs=artifacts["pairs"],
                tasks=artifacts["tasks"],
                split=artifacts["split"],
                scores=artifacts.get("scores", base_dir / "scores.parquet"),
                texts=artifacts.get("texts", base_dir / "texts.jsonl"),
                run_root=base_dir,
                run_id=run_id,
                clock=clock,
                n_draws=int(analysis.get("resamples") or 10_000),
            )
    elif stage == "export":
        if live:
            raise InvalidInputError(f"stage {stage!r} has no live operations (H10-D6a)")
        from itersum.evaluation.h10.stages_release import run_export

        run_export(
            manifest=manifest,
            results=artifacts.get("results", base_dir / "results.json"),
            freeze=base_dir / "freeze.json",
            labels=artifacts["labels"],
            pairs=artifacts["pairs"],
            comparisons=artifacts["comparisons"],
            tasks=artifacts["tasks"],
            texts=artifacts["texts"],
            sources=artifacts["sources"],
            reviews=artifacts["reviews"],
            scores=artifacts["scores"],
            selection=artifacts["selection"],
            run_root=base_dir,
            run_id=run_id,
            tag=f"H10-{str(manifest['phase'])}-{run_id}",
            clock=clock,
        )
    elif stage == "verify":
        from itersum.evaluation.h10.stages_release import run_verify

        run_verify(
            release_dir=base_dir / "release",
            run_root=base_dir,
            run_id=run_id,
            live=live,
            adapter_factory=adapter_factory,
            clock=clock,
        )
    _record_state(base_dir, stage, manifest_sha)
    return 0
