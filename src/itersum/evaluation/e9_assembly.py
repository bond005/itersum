"""E9-D4: load paired runs, validate inventories and assemble statistics.

Сборка показателей E9 из каталогов запусков E1-D7: чтение и сверка манифеста,
записей и метрик; проверка полноты состава ID для приёмочных запусков;
агрегация по языкам с выборкой R > 1, бутстрэп-интервалами и долей выбраковки.
Чистые функции над путями и структурами — без моделей и без сети.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from itersum.evaluation import runs, statistics
from itersum.evaluation.paired import ITERSUM_METHOD, PairedRow
from itersum.evaluation.report import EvaluationInputs

BOOTSTRAP_SEED = 20261230
BOOTSTRAP_REPLICATES = 10_000
CI_LEVEL = 0.95


@dataclass(frozen=True)
class LoadedRun:
    """Запуск E1-D7 с выровненными записями и метриками (E9-D4)."""

    manifest: runs.RunManifest
    rows: tuple[PairedRow, ...]
    metrics: dict[tuple[str, str], dict[str, float]]


@dataclass(frozen=True)
class LanguageStatistics:
    """Агрегаты E9-D4 одного языка."""

    tasks: tuple[str, ...]
    kinds: tuple[str, ...]
    planned: int
    succeeded: int
    failed_ids: tuple[str, ...]
    primary_population: int
    groups: tuple[statistics.GroupStatistics, ...]
    ratio_breakdown: dict[str, int]
    usage: dict[str, dict[str, int]]
    rejection_share: float | None
    rejected_candidates: int | None
    accepted_candidates: int | None
    metrics_hash: tuple[str | None, ...]
    bootstrap: dict[str, object]


def _load_rows(path: Path) -> tuple[PairedRow, ...]:
    if not path.exists():
        raise ValueError(f"missing rows file {path}")
    rows: list[PairedRow] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        data = json.loads(line)
        data["warnings"] = tuple(data.get("warnings") or ())
        rows.append(PairedRow(**data))
    return tuple(rows)


def _load_metrics(path: Path) -> dict[tuple[str, str], dict[str, float]]:
    if not path.exists():
        raise ValueError(f"missing metrics file {path}")
    metrics: dict[tuple[str, str], dict[str, float]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        data = json.loads(line)
        metrics[(str(data["id"]), str(data["method"]))] = {
            str(name): float(value) for name, value in data["metrics"].items()
        }
    return metrics


def load_run(run_dir: Path) -> LoadedRun:
    """Прочитать запуск и выровнять записи с метриками (E9-D4).

    Метрика без записи — ошибка (несогласованные артефакты), как и успешная
    пара без метрик.
    """
    manifest = runs.load_manifest(run_dir / "manifest.json")
    rows = _load_rows(run_dir / "paired_results.jsonl")
    metrics = _load_metrics(run_dir / "metrics.jsonl")
    by_key = {(row.id, row.method): row for row in rows}
    for key in metrics:
        if key not in by_key:
            raise ValueError(f"metric without row: {key[0]!r}/{key[1]!r}")
    for row in rows:
        if row.error is None and (row.id, row.method) not in metrics:
            raise ValueError(f"row without metrics: {row.id!r}/{row.method!r}")
    return LoadedRun(manifest=manifest, rows=rows, metrics=metrics)


def validate_inventory(loaded: LoadedRun) -> list[str]:
    """Несоответствия состава ID (E9-D4): приёмочный запуск требует полный
    заявленный состав; пробный — только отсутствие дублей."""
    problems: list[str] = []
    seen: set[tuple[str, str]] = set()
    for row in loaded.rows:
        key = (row.id, row.method)
        if key in seen:
            problems.append(f"duplicate row {row.id!r}/{row.method!r}")
        seen.add(key)
    if loaded.manifest.kind == "acceptance":
        present = {row.id for row in loaded.rows}
        for expected in loaded.manifest.expected_ids:
            if expected not in present:
                problems.append(f"missing id {expected!r} for {loaded.manifest.run_id!r}")
    return problems


def assemble_statistics(
    runs_by_language: Mapping[str, Sequence[LoadedRun]],
) -> dict[str, LanguageStatistics]:
    """Агрегаты E9-D4 по языкам: выборка R > 1, разности, бутстрэп, выбраковка.

    ID обязаны быть уникальными между запусками одного языка.
    """
    assembled: dict[str, LanguageStatistics] = {}
    for language, loaded_runs in runs_by_language.items():
        rows: list[PairedRow] = []
        metrics: dict[tuple[str, str], dict[str, float]] = {}
        tasks: set[str] = set()
        kinds: set[str] = set()
        for loaded in loaded_runs:
            tasks.add(loaded.manifest.task)
            kinds.add(loaded.manifest.kind)
            for row in loaded.rows:
                key = (row.id, row.method)
                if key in metrics:
                    raise ValueError(f"duplicate id {row.id!r} across runs (E9-D4)")
                rows.append(row)
            metrics.update(loaded.metrics)
        if not rows:
            raise ValueError(f"no rows for language {language!r}")
        population = statistics.select_primary_population(rows)
        deltas = statistics.paired_deltas(population, metrics)
        metric_names = sorted({name for values in metrics.values() for name in values})
        groups_by_id: dict[str, str] = {}
        for loaded in loaded_runs:
            for id_, group in loaded.manifest.source_groups.items():
                groups_by_id[id_] = group
        groups: list[statistics.GroupStatistics] = []
        for name in metric_names:
            entry = statistics.group_statistics(population, metrics, name)
            low, high = statistics.bootstrap_mean_ci(
                deltas,
                name,
                groups=groups_by_id,
                n_replicates=BOOTSTRAP_REPLICATES,
                seed=BOOTSTRAP_SEED,
                confidence=CI_LEVEL,
            )
            groups.append(
                statistics.GroupStatistics(**{**asdict(entry), "ci_low": low, "ci_high": high})
            )
        usage = statistics.usage_totals(rows)
        rejection = statistics.rejection_share(rows)
        hashes = sorted(
            hash_
            for hash_ in {loaded.manifest.metrics_hash for loaded in loaded_runs}
            if hash_ is not None
        )
        ratio_breakdown = {
            key: len(value) for key, value in statistics.breakdown_by_ratio(rows).items()
        }
        assembled[language] = LanguageStatistics(
            tasks=tuple(sorted(tasks)),
            kinds=tuple(sorted(kinds)),
            planned=len(rows) // 2,
            succeeded=len({row.id for row in rows if row.error is None}),
            failed_ids=tuple(sorted({row.id for row in rows if row.error is not None})),
            primary_population=len(population),
            groups=tuple(groups),
            ratio_breakdown=ratio_breakdown,
            usage=usage,
            rejection_share=rejection,
            rejected_candidates=usage.get(ITERSUM_METHOD, {}).get("rejected_candidates"),
            accepted_candidates=usage.get(ITERSUM_METHOD, {}).get("accepted_candidates"),
            metrics_hash=tuple(hashes),
            bootstrap={
                "seed": BOOTSTRAP_SEED,
                "replicates": BOOTSTRAP_REPLICATES,
                "confidence": CI_LEVEL,
            },
        )
    return assembled


def rouge2_by_task(
    runs_by_language: Mapping[str, Sequence[LoadedRun]], language: str, task: str
) -> float | None:
    """Средний ROUGE-2 ветки itersum по задаче (E9: GovReport)."""
    total = 0.0
    count = 0
    for loaded in runs_by_language.get(language, ()):
        if loaded.manifest.task != task:
            continue
        for (_, method), values in loaded.metrics.items():
            if method != ITERSUM_METHOD or "rouge-2" not in values:
                continue
            total += values["rouge-2"]
            count += 1
    return total / count if count else None


def threshold_inputs(
    assembled: Mapping[str, LanguageStatistics],
    runs_by_language: Mapping[str, Sequence[LoadedRun]],
    medical: Mapping[str, object] | None = None,
) -> EvaluationInputs:
    """EvaluationInputs для проверки порогов (E9-D1/D2, население R > 1)."""
    from typing import Any, cast

    medical = medical or {}
    ru_bertscore: float | None = None
    ru_bertscore_baseline: float | None = None
    en_bertscore: float | None = None
    en_bertscore_baseline: float | None = None
    for language in ("en", "ru"):
        stats = assembled.get(language)
        if stats is None:
            continue
        bert = next((entry for entry in stats.groups if entry.metric == "bertscore"), None)
        if bert is not None and bert.n_pairs > 0:
            if language == "en":
                en_bertscore = bert.mean_ours
                en_bertscore_baseline = bert.mean_baseline
            else:
                ru_bertscore = bert.mean_ours
                ru_bertscore_baseline = bert.mean_baseline
    rejected = assembled["en"].rejected_candidates if "en" in assembled else None
    accepted = assembled["en"].accepted_candidates if "en" in assembled else None
    return EvaluationInputs(
        ru_rouge2=rouge2_by_task(runs_by_language, "ru", "longbench_gov_report"),
        en_rouge2=rouge2_by_task(runs_by_language, "en", "longbench_gov_report"),
        ru_bertscore=ru_bertscore,
        ru_bertscore_baseline=ru_bertscore_baseline,
        en_bertscore=en_bertscore,
        en_bertscore_baseline=en_bertscore_baseline,
        rejected=rejected,
        accepted=accepted,
        radgraph=cast(Any, medical.get("radgraph")),
        radgraph_baseline=cast(Any, medical.get("radgraph_baseline")),
        medical_blocked=bool(medical.get("medical_blocked", False)),
    )


def render_statistics_md(assembled: Mapping[str, LanguageStatistics], lang: str) -> str:
    """Markdown-сводка E9-D4 на одном языке (labels — по параметру lang)."""
    labels = (
        {
            "title": "# E9: evaluation statistics",
            "runs": "Runs",
            "population": "Population",
            "planned": "planned",
            "succeeded": "succeeded",
            "failed": "failed IDs",
            "primary": "primary population (R > 1)",
            "metrics": "Per-metric paired statistics (primary population)",
            "ratio": "IDs by length ratio",
            "usage": "Usage totals",
            "rejection": "Rejection share (itersum, all levels)",
            "bootstrap": "Bootstrap",
        }
        if lang == "en"
        else {
            "title": "# E9: статистика оценки",
            "runs": "Запуски",
            "population": "Выборка",
            "planned": "запланировано",
            "succeeded": "успешно",
            "failed": "ID со сбоями",
            "primary": "основная выборка (R > 1)",
            "metrics": "Парные показатели по метрикам (основная выборка)",
            "ratio": "ID по категориям длины",
            "usage": "Суммарные счётчики",
            "rejection": "Доля выбраковки (itersum, все уровни)",
            "bootstrap": "Бутстрэп",
        }
    )
    lines = [labels["title"], ""]
    for language, stats in sorted(assembled.items()):
        lines.append(f"## {language.upper()}")
        lines.append("")
        lines.append(f"- {labels['runs']}: {', '.join(stats.tasks)} ({', '.join(stats.kinds)})")
        lines.append(
            f"- {labels['population']}: {labels['planned']} {stats.planned}, "
            f"{labels['succeeded']} {stats.succeeded}, "
            f"{labels['primary']}: {stats.primary_population}"
        )
        if stats.failed_ids:
            lines.append(f"- {labels['failed']}: {', '.join(stats.failed_ids)}")
        lines.append(
            f"- {labels['bootstrap']}: seed {stats.bootstrap['seed']}, "
            f"{stats.bootstrap['replicates']} replicates, "
            f"CI {stats.bootstrap['confidence']:.0%}"
        )
        lines.append("")
        lines.append(labels["metrics"])
        lines.append("")
        lines.append(
            "| metric | n | mean ours | mean baseline | mean Δ | median Δ | std | "
            "wins | ties | losses | CI95 low | CI95 high |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

        def fmt(value: float | None) -> str:
            return "-" if value is None else f"{value:.4f}"

        for entry in stats.groups:
            lines.append(
                f"| {entry.metric} | {entry.n_pairs} | {fmt(entry.mean_ours)} | "
                f"{fmt(entry.mean_baseline)} | {fmt(entry.mean_delta)} | "
                f"{fmt(entry.median_delta)} | {fmt(entry.std_delta)} | "
                f"{entry.wins} | {entry.ties} | {entry.losses} | "
                f"{fmt(entry.ci_low)} | {fmt(entry.ci_high)} |"
            )
        lines.append("")
        lines.append(labels["ratio"])
        lines.append("")
        for group, count in sorted(stats.ratio_breakdown.items()):
            lines.append(f"- {group}: {count}")
        lines.append("")
        lines.append(labels["usage"])
        lines.append("")
        lines.append("| method | requests | input | output | cache | accepted | rejected |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for method in sorted(stats.usage):
            usage = stats.usage[method]
            accepted = usage.get("accepted_candidates")
            rejected = usage.get("rejected_candidates")
            lines.append(
                f"| {method} | {usage.get('requests', 0)} | {usage.get('input_tokens', 0)} | "
                f"{usage.get('output_tokens', 0)} | {usage.get('cache_hits', 0)} | "
                f"{'-' if accepted is None else accepted} | "
                f"{'-' if rejected is None else rejected} |"
            )
        lines.append("")
        share = stats.rejection_share
        if share is None:
            rejection_text = "NOT-RUN"
        else:
            rejection_text = (
                f"{share:.4%} ({stats.rejected_candidates} / {stats.accepted_candidates})"
            )
        lines.append(f"{labels['rejection']}: {rejection_text}")
        lines.append("")
    return "\n".join(lines) + "\n"
