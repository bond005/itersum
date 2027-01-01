"""H10-D6a milestone 4: export and verify stages.

``export`` готовит каталог ``release/`` по D6c: проекции A/B и C, очищенные
тексты (подавление по ``redistribute_ok=false`` с причиной), метрики по ID,
солёные детерминированные псевдонимы рецензентов, строки лицензий и атрибуции,
карточки EN/RU, release.yaml, хеши файлов, счётчики для сверки и замороженный
выбор. Публикацию выполняет владелец — этап только готовит каталог.
``verify`` (D6d) работает по каталогу выпуска в чистом окружении: сверяет
хеши, разбирает release.yaml без предупреждений, повторяет подбор без моделей
(совпадение ID и чисел в пределах 1e−10), сверяет ``rows_in = ok + excluded +
failed + pending`` и проверяет выборку F1 по D5a при ``--live`` (локальный
офлайн-кэш HF), иначе записывает её как ``skipped``.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from itersum.evaluation.h10.canonical import sha256_hex
from itersum.evaluation.h10.contracts import MODEL_BY_ID
from itersum.evaluation.h10.errors import IntegrityError, InvalidInputError
from itersum.evaluation.h10.logs import EventLog
from itersum.evaluation.h10.selection import select_winners
from itersum.evaluation.h10.stages import SOURCES_OPTIONAL, SOURCES_REQUIRED
from itersum.evaluation.h10.tables import (
    LABEL_FIELDS,
    LABEL_OPTIONAL,
    PAIR_FIELDS,
    PAIR_OPTIONAL,
    SCORE_FIELDS,
    SCORE_OPTIONAL,
    TASK_FIELDS,
    TEXT_FIELDS,
    read_table,
)

COMPARISON_FIELDS = ("comparison_id", "task_id", "left_pair", "right_pair", "stratum")
REVIEW_FIELDS = ("review_id", "item_id", "reviewer_id", "kind", "view", "order", "status")
REVIEW_OPTIONAL = ("score", "coverage", "support", "choice", "evidence", "reason", "request_id")
STATUS_FIELDS = ("ok", "excluded", "failed", "pending")
CARD_EN = """# H10 release {tag}

Long-answer BERTScore encoder and layer selection study (H10). Language: RU/EN.
Fields: {fields}. License notices and attribution per source accompany the
tables. Citation: {citation}. Instructions for adding external scores are in
release.yaml. Pseudonymized reviewer IDs. Release tag: {tag}.
"""
CARD_RU = """# Выпуск H10 {tag}

Исследование выбора энкодера и слоя BERTScore для длинных ответов (H10).
Языки: русский и английский. Поля: {fields}. Лицензии и атрибуция источников
прилагаются к таблицам. Цитирование: {citation}. Инструкция по добавлению
внешних оценок — в release.yaml. Идентификаторы рецензентов псевдонимизированы.
Тег выпуска: {tag}.
"""


def run_export(
    *,
    manifest: Mapping[str, Any],
    results: Path,
    freeze: Path,
    labels: Path,
    pairs: Path,
    comparisons: Path,
    tasks: Path,
    texts: Path,
    sources: Path,
    reviews: Path,
    scores: Path,
    selection: Path,
    run_root: Path,
    run_id: str,
    pseudonym_salt: str | None = None,
    tag: str = "H10-release",
    citation: str = "",
    clock: Callable[[], float] | None = None,
) -> dict[str, Any]:
    """Проекции D6c в ``release/``; публикация — отдельное действие владельца."""
    events = EventLog(run_root, run_id=run_id, stage="export", clock=clock)
    events.event("start")
    approval = manifest.get("approval")
    permitted = approval.get("permitted") if isinstance(approval, dict) else []
    if not isinstance(permitted, list) or "export" not in permitted:
        raise InvalidInputError(
            "export requires approval.permitted to include 'export' (H10-D6c)"
        )
    salt = pseudonym_salt
    if salt is None:
        import os

        salt = os.environ.get("H10_PSEUDONYM_SALT")
    if not isinstance(salt, str) or len(salt) < 16:
        raise InvalidInputError(
            "export needs a pseudonym salt (H10_PSEUDONYM_SALT, ≥ 16 chars)"
        )
    task_rows = read_table(tasks, TASK_FIELDS)
    tasks_by_id = {str(row["task_id"]): row for row in task_rows}
    pair_rows = read_table(pairs, PAIR_FIELDS, PAIR_OPTIONAL)
    label_rows = read_table(labels, LABEL_FIELDS, LABEL_OPTIONAL)
    comparison_rows = read_table(comparisons, COMPARISON_FIELDS)
    text_rows = read_table(texts, TEXT_FIELDS)
    source_rows = read_table(sources, SOURCES_REQUIRED, SOURCES_OPTIONAL)
    review_rows = read_table(reviews, REVIEW_FIELDS, REVIEW_OPTIONAL)
    score_rows = read_table(scores, SCORE_FIELDS, SCORE_OPTIONAL)
    selection_payload = json.loads(selection.read_text(encoding="utf-8"))
    del results, freeze  # связывание уже зафиксировано; в каталог попадает выбор и хеши

    release_dir = run_root / "release"
    release_dir.mkdir(exist_ok=True)
    source_by_id = {str(row["source_id"]): row for row in source_rows}

    def pseudonym(identifier: str) -> str:
        return "rev-" + hashlib.sha256((salt + identifier).encode("utf-8")).hexdigest()[:16]

    # Проекции A/B и C (D6c).
    ab_rows: list[dict[str, Any]] = []
    for label in label_rows:
        item = str(label["item_id"])
        pair = next((row for row in pair_rows if str(row["pair_id"]) == item), None)
        if pair is None or pair["status"] != "ok":
            continue
        task = tasks_by_id.get(str(pair["task_id"]))
        if task is None or task["track"] not in ("A", "B"):
            continue
        ab_rows.append(
            {
                "item_id": item,
                "group_id": str(task["group_id"]),
                "task": str(task["task"]),
                "language": str(task["language"]),
                "split": str(task["split"]),
                "bin": str(task["target_bin"]),
                "reference": str(task["reference_id"]),
                "candidate": str(pair["candidate_id"]),
                "quality": label.get("quality"),
                "origin": str(pair["origin"]),
            }
        )
    ab_rows.sort(key=lambda row: str(row["item_id"]))
    c_rows: list[dict[str, Any]] = []
    for comparison in comparison_rows:
        comparison_id = str(comparison["comparison_id"])
        task = tasks_by_id.get(str(comparison["task_id"]))
        if task is None:
            continue
        label = next(
            (row for row in label_rows if str(row["item_id"]) == comparison_id),
            {},
        )
        left = next(
            (row for row in pair_rows if str(row["pair_id"]) == str(comparison["left_pair"])),
            {},
        )
        right = next(
            (row for row in pair_rows if str(row["pair_id"]) == str(comparison["right_pair"])),
            {},
        )
        c_rows.append(
            {
                "comparison_id": comparison_id,
                "group_id": str(task["group_id"]),
                "task": str(task["task"]),
                "language": str(task["language"]),
                "anchor": str(task["reference_id"]),
                "left": str(left["candidate_id"]) if left else None,
                "right": str(right["candidate_id"]) if right else None,
                "choice": label.get("choice") if label else None,
                "stratum": str(comparison["stratum"]),
            }
        )
    c_rows.sort(key=lambda row: str(row["comparison_id"]))

    # Очищенные тексты: подавление по redistribute_ok (D6c).
    def cleared(row: Mapping[str, Any]) -> dict[str, Any]:
        if not row["source_ids"]:
            return dict(row)
        denied = sorted(
            source
            for source in row["source_ids"]
            if str(source) not in source_by_id
            or source_by_id[str(source)].get("redistribute_ok") is not True
        )
        if not denied:
            return dict(row)
        suppressed = {
            key: value for key, value in row.items() if key not in ("text", "sha256")
        }
        suppressed["reason"] = "redistribute_ok=false"
        return suppressed

    cleared_texts = sorted(
        (cleared(row) for row in text_rows), key=lambda row: str(row["text_id"])
    )

    # Метрики по ID (только ok).
    metric_rows: list[dict[str, Any]] = []
    for row in score_rows:
        if row["status"] != "ok":
            continue
        spec = MODEL_BY_ID.get(str(row["model"]))
        if spec is None:
            continue
        metric_rows.append(
            {
                "pair_id": str(row["pair_id"]),
                "config": f"{spec.key}:{int(row['layer'])}:{row['mode']}",
                "f1": row["f1"],
            }
        )
    metric_rows.sort(key=lambda row: (str(row["pair_id"]), str(row["config"])))

    # Псевдонимизированные разборы.
    cleared_reviews = sorted(
        (
            {**row, "reviewer_id": pseudonym(str(row["reviewer_id"]))}
            for row in review_rows
        ),
        key=lambda row: str(row["review_id"]),
    )

    # Очищенные метаданные источников (без локаторов).
    source_meta = sorted(
        (
            {
                key: value
                for key, value in row.items()
                if key not in ("locator", "raw_sha256", "clean_sha256")
            }
            for row in source_rows
        ),
        key=lambda row: str(row["source_id"]),
    )

    def _write(name: str, rows: Sequence[Mapping[str, Any]]) -> None:
        (release_dir / name).write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )

    _write("ab.jsonl", ab_rows)
    _write("c.jsonl", c_rows)
    _write("texts.jsonl", cleared_texts)
    _write("scores.jsonl", metric_rows)
    _write("reviews.jsonl", cleared_reviews)
    _write("sources.jsonl", source_meta)

    languages = sorted({str(row["language"]) for row in task_rows})
    tasks_names = sorted({str(row["task"]) for row in task_rows})
    bins = sorted({str(row["target_bin"]) for row in task_rows})
    (release_dir / "release.yaml").write_text(
        json.dumps(
            {
                "schema": "H10.1",
                "tag": tag,
                "citation": citation,
                "license": "CC-BY-4.0",
                "languages": languages,
                "tasks": tasks_names,
                "bins": bins,
                "tables": [
                    "ab.jsonl",
                    "c.jsonl",
                    "texts.jsonl",
                    "scores.jsonl",
                    "reviews.jsonl",
                    "sources.jsonl",
                ],
                "instructions": "Append external metric tables keyed by (pair_id, config) "
                "and cite this tag.",
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n",
        encoding="utf-8",
    )
    (release_dir / "DATASET_CARD.md").write_text(
        CARD_EN.format(
            tag=tag,
            fields="item_id, group_id, task, reference, candidate, quality",
            citation=citation,
        ),
        encoding="utf-8",
    )
    (release_dir / "DATASET_CARD_ru.md").write_text(
        CARD_RU.format(
            tag=tag,
            fields="item_id, group_id, task, reference, candidate, quality",
            citation=citation,
        ),
        encoding="utf-8",
    )

    # Счётчики для сверки (rows_in = ok + excluded + failed + pending).
    def counts(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
        tally = Counter(str(row.get("status", "ok")) for row in rows)
        result = {field: int(tally.get(field, 0)) for field in STATUS_FIELDS}
        result["rows_in"] = len(rows)
        return result

    tables_counts = {
        "pairs": counts(pair_rows),
        "labels": counts(label_rows),
        "comparisons": counts(comparison_rows),
        "reviews": counts(review_rows),
    }
    selection_section = {
        "track": selection_payload.get("track"),
        "language": selection_payload.get("language"),
        "task": selection_payload.get("task"),
        "bin": selection_payload.get("bin"),
        "modern": selection_payload.get("modern"),
        "legacy": selection_payload.get("legacy"),
        "r": selection_payload.get("r"),
    }
    hashes = {
        name: sha256_hex((release_dir / name).read_bytes())
        for name in (
            "release.yaml",
            "ab.jsonl",
            "c.jsonl",
            "texts.jsonl",
            "scores.jsonl",
            "reviews.jsonl",
            "sources.jsonl",
            "DATASET_CARD.md",
            "DATASET_CARD_ru.md",
        )
    }
    payload: dict[str, Any] = {
        "schema": "H10.1",
        "run_id": run_id,
        "tag": tag,
        "citation": citation,
        "counts": tables_counts,
        "selection": selection_section,
        "hashes": hashes,
    }
    _write("release.json", [payload])
    events.event("finish", tag=tag)
    return payload


def run_verify(
    *,
    release_dir: Path,
    run_root: Path,
    run_id: str,
    live: bool = False,
    adapter_factory: Any = None,
    clock: Callable[[], float] | None = None,
) -> dict[str, Any]:
    """Сверка выпуска (D6d): хеши, YAML, повтор подбора, статусы, выборка F1."""
    events = EventLog(run_root, run_id=run_id, stage="verify", clock=clock)
    events.event("start")
    manifest_path = release_dir / "release.json"
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise IntegrityError(f"cannot read release manifest {manifest_path}: {exc}") from exc
    if not isinstance(raw, dict) or raw.get("schema") != "H10.1":
        raise IntegrityError(f"release manifest {manifest_path} is not an H10.1 object")
    checks: dict[str, Any] = {}
    failed: list[str] = []

    # Хеши файлов.
    hash_problems: list[str] = []
    for name, expected in sorted((raw.get("hashes") or {}).items()):
        path = release_dir / name
        if not path.exists():
            hash_problems.append(f"missing {name}")
            continue
        if sha256_hex(path.read_bytes()) != expected:
            hash_problems.append(f"hash mismatch {name}")
    checks["hashes"] = {"pass": not hash_problems, "problems": hash_problems}
    if hash_problems:
        failed.append("hashes")

    # release.yaml без предупреждений.
    yaml_problem: str | None = None
    try:
        import yaml  # type: ignore[import-untyped]

        parsed = yaml.safe_load((release_dir / "release.yaml").read_text(encoding="utf-8"))
        if not isinstance(parsed, dict) or parsed.get("schema") != "H10.1":
            yaml_problem = "unexpected release.yaml shape"
    except Exception as exc:  # yaml.YAMLError и ошибки чтения
        yaml_problem = str(exc)
    checks["yaml"] = {"pass": yaml_problem is None, "problem": yaml_problem}
    if yaml_problem:
        failed.append("yaml")

    # Сверка статусов: rows_in = ok + excluded + failed + pending.
    counts = raw.get("counts") or {}
    reconciliation_problems: list[str] = []
    for table, tally in sorted(counts.items()):
        if not isinstance(tally, dict):
            reconciliation_problems.append(f"bad counts for {table}")
            continue
        rows_in = int(tally.get("rows_in", 0))
        status_sum = sum(int(tally.get(field, 0)) for field in STATUS_FIELDS)
        if rows_in != status_sum:
            reconciliation_problems.append(
                f"counts inconsistent for {table}: rows_in={rows_in} != {status_sum}"
            )
    checks["reconciliation"] = {
        "pass": not reconciliation_problems,
        "problems": reconciliation_problems,
    }
    if reconciliation_problems:
        failed.append("reconciliation")

    # Повтор подбора без моделей (D6d): released development-данные.
    replay = _replay_selection(release_dir, raw)
    checks["selection_replay"] = replay
    if not replay["pass"]:
        failed.append("selection_replay")

    # Выборка F1 по D5a: только с --live (локальный офлайн-кэш).
    if live:
        f1_sample = _f1_sample_check(release_dir, adapter_factory)
        checks["f1_sample"] = f1_sample
        if not f1_sample["pass"]:
            failed.append("f1_sample")
    else:
        checks["f1_sample"] = {"status": "skipped", "pass": True}

    payload: dict[str, Any] = {
        "schema": "H10.1",
        "run_id": run_id,
        "pass": not failed,
        "checks": checks,
    }
    tmp = run_root / "verification.json.tmp"
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    tmp.replace(run_root / "verification.json")
    events.event("finish", pass_=not failed)
    if failed:
        raise IntegrityError("verification failed: " + ", ".join(failed))
    return payload


def _replay_selection(release_dir: Path, raw: Mapping[str, Any]) -> dict[str, Any]:
    from itersum.evaluation.h10.contracts import parse_config

    selection = raw.get("selection") or {}
    try:
        ab_rows = [
            json.loads(line)
            for line in (release_dir / "ab.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        score_rows = [
            json.loads(line)
            for line in (release_dir / "scores.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except (OSError, ValueError) as exc:
        return {"pass": False, "problem": str(exc)}
    development = {
        str(row["item_id"]): row
        for row in ab_rows
        if row.get("split") == "development" and row.get("quality") is not None
    }
    configs = sorted({str(row["config"]) for row in score_rows})
    refs = [parse_config(cid) for cid in configs]
    targets = {pair_id: float(row["quality"]) for pair_id, row in development.items()}
    matrix: dict[str, dict[str, float]] = {}
    for row in score_rows:
        if str(row["pair_id"]) not in development:
            continue
        matrix.setdefault(str(row["config"]), {})[str(row["pair_id"])] = float(row["f1"])
    modern = selection.get("modern")
    legacy = selection.get("legacy")
    expected_r = selection.get("r") or {}
    try:
        result = select_winners(refs, targets, matrix)
    except Exception as exc:
        return {"pass": False, "problem": str(exc)}
    modern_id = _config_of(result.modern) if result.modern is not None else None
    legacy_id = _config_of(result.legacy) if result.legacy is not None else None
    r_matches = True
    for cid, value in expected_r.items():
        if not isinstance(value, (int, float)):
            continue
        replayed = result.r.get(cid)
        if replayed is None or abs(float(replayed) - float(value)) > 1e-10:
            r_matches = False
    pass_ = modern_id == modern and legacy_id == legacy and r_matches
    return {
        "pass": pass_,
        "modern": modern_id,
        "legacy": legacy_id,
        "r": result.r,
        "n_items": result.n_items,
    }


def _config_of(ref: Any) -> str:
    return f"{ref.key}:{ref.layer}:{ref.mode}"


def _f1_sample_check(release_dir: Path, adapter_factory: Any) -> dict[str, Any]:
    """Выборка F1 по D5a на локальных весах (офлайн-кэш HF); совпадение 1e−10."""
    from itersum.evaluation.h10.matching import match_pair

    pairs = [
        json.loads(line)
        for line in (release_dir / "scores.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    sample = sorted({str(row["pair_id"]) for row in pairs})[:5]
    if not sample:
        return {"status": "skipped", "pass": True, "reason": "no pairs released"}
    texts = {
        str(row["text_id"]): row
        for row in (
            json.loads(line)
            for line in (release_dir / "texts.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
        if "text" in row
    }
    ab = {
        str(row["item_id"]): row
        for row in (
            json.loads(line)
            for line in (release_dir / "ab.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    from itersum.evaluation.h10.encoders import load_handle

    factory = adapter_factory if adapter_factory is not None else None
    checked = 0
    for pair_id in sample:
        row = ab.get(pair_id)
        if row is None:
            continue
        reference = texts.get(str(row["reference"]))
        candidate = texts.get(str(row["candidate"]))
        released = next(
            (r for r in pairs if str(r["pair_id"]) == pair_id), None
        )
        if reference is None or candidate is None or released is None:
            continue
        cid = str(released["config"])
        key, layer_text, mode = cid.split(":")
        handle = load_handle(key) if factory is None else factory.handle(key)
        adapter = handle.encoder(int(layer_text))
        _precision, _recall, f1 = match_pair(
            str(candidate["text"]), str(reference["text"]), adapter, mode
        )
        if abs(float(f1) - float(released["f1"])) > 1e-10:
            return {"status": "checked", "pass": False, "pair_id": pair_id}
        checked += 1
    if checked == 0:
        return {"status": "skipped", "pass": True, "reason": "no checkable pairs"}
    return {"status": "checked", "pass": True, "checked": checked}
