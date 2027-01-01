"""H10-D6a milestone 4: validate, freeze and test stages.

``validate`` считает ворота D6a §Pilot.4 на разбиении validation (каппа
читателей ≥ 0.60, ρ Спирмена quality↔human ≥ 0.70 для A/B, согласие ≥ 70% на
решающих C и ≥ 50% решающих сравнений) и отчёты (сдвиг распределения,
пропуски, несогласие оценщиков, стоимость); непройденные ворота пишут
``validation.json`` с ``pass=false`` и завершают этап кодом 4. ``freeze``
связывает выбор, разбиение, метки, код и настройки манифеста подписью
хранителя HMAC-SHA256 и запрещает метки test до заморозки. ``test`` проверяет
подпись и неизменность файлов до чтения любой строки test, никогда не
перевыбирает и пишет ``results.json``: корреляции замороженных конфигураций
и фикс-слоёв D5a, контрасты H1–H3 с ресемплингом целых групп (Бонферрони
0.625/99.375 для H1/H2, исследовательские 2.5/97.5 для остальных, правило
«более 1% неопределённых»), H5 для коротких корзин, H4 переноса B→A при
наличии обеих строк подбора, точность предпочтений D5b.4 и контроли D5b.5.
"""

from __future__ import annotations

import hmac
import json
import math
import os
import statistics
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from itersum.evaluation.h10.accuracy import (
    pair_level_accuracy,
    spearman_avg_ranks,
)
from itersum.evaluation.h10.canonical import canonical_sha256, sha256_hex
from itersum.evaluation.h10.contracts import parse_config
from itersum.evaluation.h10.controls import (
    grouped_means,
    length_ratio,
    tfidf_cosines,
    word_jaccard,
)
from itersum.evaluation.h10.errors import IntegrityError, InvalidInputError
from itersum.evaluation.h10.logs import EventLog
from itersum.evaluation.h10.resampling import draw_indices, interval, undefined_share
from itersum.evaluation.h10.selection import pearson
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

KAPPA_THRESHOLD = 0.60
SPEARMAN_THRESHOLD = 0.70
C_AGREEMENT_THRESHOLD = 0.70
C_DECISIVE_THRESHOLD = 0.50
SPLIT_FIELDS = ("group_id", "split", "reserved", "source_ids")
COMPARISON_FIELDS = ("comparison_id", "task_id", "left_pair", "right_pair", "stratum")
REVIEW_FIELDS = ("review_id", "item_id", "reviewer_id", "kind", "view", "order", "status")
REVIEW_OPTIONAL = ("score", "coverage", "support", "choice", "evidence", "reason", "request_id")
ATTEMPT_FIELDS = (
    "request_id",
    "key",
    "attempt",
    "finish_reason",
    "input_tokens",
    "output_tokens",
    "cost",
    "ok",
)
FREEZE_SCHEME = "hmac-sha256"
FREEZE_SIGNER = "custodian"


def _utc(clock: Callable[[], float] | None) -> str:
    if clock is not None:
        return datetime.fromtimestamp(clock(), tz=UTC).isoformat()
    return datetime.now(UTC).isoformat()


def quadratic_weighted_kappa(a: Sequence[float], b: Sequence[float]) -> float:
    """Квадратично-взвешенная каппа Коэна на целых оценках (D4c)."""
    if len(a) != len(b):
        raise ValueError("kappa rating length mismatch")
    if not a:
        raise ValueError("kappa needs at least one pair of ratings")
    left = [int(x) for x in a]
    right = [int(x) for x in b]
    labels = sorted({*left, *right})
    if len(labels) == 1:
        return 1.0
    index = {label: position for position, label in enumerate(labels)}
    size = len(labels)
    observed = np.zeros((size, size), dtype=np.float64)
    for x, y in zip(left, right, strict=True):
        observed[index[x], index[y]] += 1.0
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0)) / len(left)
    weight = np.zeros((size, size), dtype=np.float64)
    for i in range(size):
        for j in range(size):
            weight[i, j] = ((i - j) / (size - 1)) ** 2
    denominator = float((weight * expected).sum())
    if denominator <= 0.0:
        return 1.0
    return 1.0 - float((weight * observed).sum()) / denominator


def read_selection(path: Path) -> dict[str, Any]:
    """Прочитать и проверить форму ``selection.json`` (H10-D6a)."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise InvalidInputError(f"cannot read selection {path}: {exc}") from exc
    if not isinstance(raw, dict) or raw.get("schema") != "H10.1":
        raise InvalidInputError(f"selection {path} is not an H10.1 object")
    for field in ("track", "language", "task", "bin", "panel", "target"):
        value = raw.get(field)
        if not isinstance(value, str) or not value:
            raise InvalidInputError(f"selection {path}: missing {field}")
    for field in ("modern", "legacy"):
        value = raw.get(field)
        if value is not None and (not isinstance(value, str) or not value):
            raise InvalidInputError(f"selection {path}: invalid {field} {value!r}")
    return raw


def _split_map(path: Path) -> dict[str, str]:
    rows = read_table(path, SPLIT_FIELDS)
    result: dict[str, str] = {}
    for row in rows:
        group = str(row["group_id"])
        if group in result:
            raise IntegrityError(f"duplicate group_id {group!r} in {path}")
        result[group] = str(row["split"])
    return result


def _join_labels_to_pairs(
    labels: Sequence[dict[str, Any]],
    pairs: Sequence[dict[str, Any]],
    tasks: Sequence[dict[str, Any]],
    split_map: Mapping[str, str],
) -> dict[str, str]:
    """Карта item_id (label) → split через пары/задания; нестыковка — код 4."""
    task_by_id = {str(row["task_id"]): row for row in tasks}
    pair_by_id = {str(row["pair_id"]): row for row in pairs}
    result: dict[str, str] = {}
    for label in labels:
        item = str(label["item_id"])
        pair = pair_by_id.get(item)
        if pair is None:
            raise IntegrityError(f"label item {item!r} cannot be joined to a pair (H10-D6a freeze)")
        task = task_by_id.get(str(pair["task_id"]))
        if task is None:
            raise IntegrityError(f"pair {item!r} task missing at freeze (H10-D6a)")
        split = split_map.get(str(task["group_id"]))
        if split is None:
            raise IntegrityError(f"pair {item!r} group missing from split (H10-D6a)")
        result[item] = split
    return result


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def run_validate(
    *,
    selections: Sequence[Path],
    labels: Path,
    pairs: Path,
    split: Path,
    tasks: Path,
    reviews: Path,
    agreement: Path,
    comparisons: Path,
    attempts: Path | None = None,
    run_root: Path,
    run_id: str,
    clock: Callable[[], float] | None = None,
) -> dict[str, Any]:
    """Ворота D6a §Pilot.4 на validation → ``validation.json`` (код 4 при провале)."""
    del agreement  # человеческая сторона согласия — из reviews (D4c)
    events = EventLog(run_root, run_id=run_id, stage="validate", clock=clock)
    events.event("start")
    winners = [read_selection(path) for path in selections]
    split_map = _split_map(split)
    task_rows = read_table(tasks, TASK_FIELDS)
    tasks_by_id = {str(row["task_id"]): row for row in task_rows}
    label_rows = read_table(labels, LABEL_FIELDS, LABEL_OPTIONAL)
    review_rows = read_table(reviews, REVIEW_FIELDS, REVIEW_OPTIONAL)
    comparison_rows = read_table(comparisons, COMPARISON_FIELDS)
    attempt_rows = read_table(attempts, ATTEMPT_FIELDS) if attempts is not None else []

    def task_split(task_id: str) -> str:
        task = tasks_by_id.get(task_id)
        if task is None:
            raise IntegrityError(f"task {task_id!r} missing from tasks (validate)")
        return split_map[str(task["group_id"])]

    validation_tasks = [row for row in task_rows if task_split(str(row["task_id"])) == "validation"]
    validation_pairs = [
        row
        for row in read_table(pairs, PAIR_FIELDS, PAIR_OPTIONAL)
        if row["status"] == "ok"
        and str(row["task_id"]) in {str(t["task_id"]) for t in validation_tasks}
    ]
    pair_ids = {str(row["pair_id"]) for row in validation_pairs}
    pair_task = {str(row["pair_id"]): str(row["task_id"]) for row in validation_pairs}
    labels_by_item = {str(row["item_id"]): row for row in label_rows}
    task_by_pair = {pair_id: tasks_by_id[task_id] for pair_id, task_id in pair_task.items()}

    gates: list[dict[str, Any]] = []
    blocked: list[str] = []

    # Каппа читателей по (язык, задание) для A/B на разборах kind=human.
    for language in ("en", "ru"):
        for task_name in sorted(
            {
                str(t["task"])
                for t in validation_tasks
                if t["track"] in ("A", "B") and t["language"] == language
            }
        ):
            cell_pairs = {
                pair_id
                for pair_id, task in task_by_pair.items()
                if task["language"] == language and task["task"] == task_name
            }
            per_item: dict[str, list[int]] = {}
            for review in review_rows:
                if review["kind"] != "human":
                    continue
                item = str(review["item_id"])
                score = review.get("score")
                if item in cell_pairs and isinstance(score, int) and not isinstance(score, bool):
                    per_item.setdefault(item, []).append(score)
            pairs_of_scores = [scores for scores in per_item.values() if len(scores) == 2]
            if not pairs_of_scores:
                gates.append(
                    _gate(
                        "reader_kappa",
                        language,
                        task_name,
                        None,
                        KAPPA_THRESHOLD,
                        False,
                        0,
                        "absent_readers",
                    )
                )
                blocked.append("absent_readers")
                continue
            kappa = quadratic_weighted_kappa(
                [scores[0] for scores in pairs_of_scores],
                [scores[1] for scores in pairs_of_scores],
            )
            gates.append(
                _gate(
                    "reader_kappa",
                    language,
                    task_name,
                    kappa,
                    KAPPA_THRESHOLD,
                    kappa >= KAPPA_THRESHOLD,
                    len(pairs_of_scores),
                    None if kappa >= KAPPA_THRESHOLD else "below_threshold",
                )
            )

    # ρ Спирмена quality↔human по (язык, задание) A/B.
    for language in ("en", "ru"):
        for task_name in sorted(
            {
                str(t["task"])
                for t in validation_tasks
                if t["track"] in ("A", "B") and t["language"] == language
            }
        ):
            qualities: list[float] = []
            humans: list[float] = []
            for pair_id in sorted(pair_ids):
                task = task_by_pair.get(pair_id)
                label = labels_by_item.get(pair_id)
                if (
                    task is None
                    or task["language"] != language
                    or task["task"] != task_name
                    or label is None
                ):
                    continue
                quality = label.get("quality")
                human = label.get("human")
                if (
                    isinstance(quality, (int, float))
                    and not isinstance(quality, bool)
                    and isinstance(human, (int, float))
                    and not isinstance(human, bool)
                ):
                    qualities.append(float(quality))
                    humans.append(float(human))
            if len(qualities) < 2:
                gates.append(
                    _gate(
                        "spearman_quality_human",
                        language,
                        task_name,
                        None,
                        SPEARMAN_THRESHOLD,
                        False,
                        len(qualities),
                        "missing_labels",
                    )
                )
                continue
            rho = spearman_avg_ranks(qualities, humans)
            gates.append(
                _gate(
                    "spearman_quality_human",
                    language,
                    task_name,
                    rho,
                    SPEARMAN_THRESHOLD,
                    rho is not None and rho >= SPEARMAN_THRESHOLD,
                    len(qualities),
                    "constant"
                    if rho is None
                    else (None if rho >= SPEARMAN_THRESHOLD else "below_threshold"),
                )
            )

    # Ворота C: доля решающих сравнений и согласие на них.
    c_tasks = [t for t in validation_tasks if t["track"] == "C"]
    if c_tasks:
        c_task_ids = {str(t["task_id"]) for t in c_tasks}
        c_comparisons = [c for c in comparison_rows if str(c["task_id"]) in c_task_ids]
        decisive = 0
        agreed = 0
        for comparison in c_comparisons:
            label = labels_by_item.get(str(comparison["comparison_id"]))
            if label is None:
                continue
            model_choice = label.get("choice")
            human_choice = label.get("human_choice")
            if model_choice in ("left", "right"):
                decisive += 1
                if human_choice == model_choice:
                    agreed += 1
        if not c_comparisons:
            blocked.append("missing_comparisons")
            gates.append(
                _gate(
                    "c_decisive_share",
                    "en",
                    "C",
                    None,
                    C_DECISIVE_THRESHOLD,
                    False,
                    0,
                    "missing_comparisons",
                )
            )
            gates.append(
                _gate(
                    "c_decisive_agreement",
                    "en",
                    "C",
                    None,
                    C_AGREEMENT_THRESHOLD,
                    False,
                    0,
                    "missing_comparisons",
                )
            )
        else:
            share = decisive / len(c_comparisons)
            gates.append(
                _gate(
                    "c_decisive_share",
                    "en",
                    "C",
                    share,
                    C_DECISIVE_THRESHOLD,
                    share >= C_DECISIVE_THRESHOLD,
                    len(c_comparisons),
                    None,
                )
            )
            c_agreement = agreed / decisive if decisive else None
            gates.append(
                _gate(
                    "c_decisive_agreement",
                    "en",
                    "C",
                    c_agreement,
                    C_AGREEMENT_THRESHOLD,
                    c_agreement is not None and c_agreement >= C_AGREEMENT_THRESHOLD,
                    decisive,
                    "no_decisive" if decisive == 0 else None,
                )
            )

    passed = all(gate["pass"] for gate in gates) and not blocked

    # Отчёты.
    all_pair_rows = read_table(pairs, PAIR_FIELDS, PAIR_OPTIONAL)
    all_pair_task = {str(row["pair_id"]): str(row["task_id"]) for row in all_pair_rows}
    shift_rows: list[dict[str, Any]] = []
    for language in ("en", "ru"):
        for task_name in sorted({str(t["task"]) for t in task_rows if t["language"] == language}):
            dev_values: list[float] = []
            val_values: list[float] = []
            for pair_id, label in labels_by_item.items():
                task_id = all_pair_task.get(pair_id)
                if task_id is None:
                    continue
                task = tasks_by_id.get(task_id)
                if task is None or task["language"] != language or task["task"] != task_name:
                    continue
                quality = label.get("quality")
                if not isinstance(quality, (int, float)) or isinstance(quality, bool):
                    continue
                split_name = task_split(task_id)
                if split_name == "development":
                    dev_values.append(float(quality))
                elif split_name == "validation":
                    val_values.append(float(quality))
            if dev_values and val_values:
                shift_rows.append(
                    {
                        "language": language,
                        "task": task_name,
                        "dev_mean": statistics.fmean(dev_values),
                        "val_mean": statistics.fmean(val_values),
                        "delta": statistics.fmean(val_values) - statistics.fmean(dev_values),
                    }
                )

    disagreements: list[float] = []
    for pair_id in sorted(pair_ids):
        label = labels_by_item.get(pair_id)
        if label is None:
            continue
        mistral = label.get("mistral")
        glm = label.get("glm")
        if (
            isinstance(mistral, (int, float))
            and not isinstance(mistral, bool)
            and isinstance(glm, (int, float))
            and not isinstance(glm, bool)
        ):
            disagreements.append(abs(float(mistral) - float(glm)))
    missing_labels = sum(1 for pair_id in pair_ids if labels_by_item.get(pair_id) is None)
    cost_total = sum(
        float(row["cost"]) for row in attempt_rows if isinstance(row.get("cost"), (int, float))
    )

    winners_report: list[dict[str, Any]] = []
    for selection in winners:
        cell_pairs = {
            pair_id
            for pair_id, task in task_by_pair.items()
            if task["language"] == selection["language"]
            and task["task"] == selection["task"]
            and task["target_bin"] == selection["bin"]
        }
        missing_quality = sum(
            1
            for pair_id in cell_pairs
            if not (
                isinstance(labels_by_item.get(pair_id, {}).get("quality"), (int, float))
                and not isinstance(labels_by_item.get(pair_id, {}).get("quality"), bool)
            )
        )
        missing_human = sum(
            1
            for pair_id in cell_pairs
            if not (
                isinstance(labels_by_item.get(pair_id, {}).get("human"), (int, float))
                and not isinstance(labels_by_item.get(pair_id, {}).get("human"), bool)
            )
        )
        winners_report.append(
            {
                "track": selection["track"],
                "language": selection["language"],
                "task": selection["task"],
                "bin": selection["bin"],
                "modern": selection["modern"],
                "legacy": selection["legacy"],
                "missing_quality": missing_quality,
                "missing_human": missing_human,
            }
        )

    payload: dict[str, Any] = {
        "schema": "H10.1",
        "run_id": run_id,
        "pass": passed,
        "winners": winners_report,
        "gates": gates,
        "blocked": blocked,
        "reports": {
            "distribution_shift": shift_rows,
            "rater_disagreement": {
                "median_abs_diff": statistics.median(disagreements) if disagreements else None,
                "n_items": len(disagreements),
            },
            "missingness": {
                "validation_pairs": len(pair_ids),
                "labels_missing": missing_labels,
            },
            "cost": {"total": cost_total, "n_attempts": len(attempt_rows)},
        },
    }
    _write_json_atomic(run_root / "validation.json", payload)
    events.event("finish", pass_=passed)
    if not passed:
        reasons = sorted(
            {gate["reason"] for gate in gates if not gate["pass"] and gate["reason"]} | set(blocked)
        )
        raise IntegrityError(
            "validation gates failed: " + (", ".join(reasons) if reasons else "blocked")
        )
    return payload


def _gate(
    gate: str,
    language: str,
    task: str,
    value: float | None,
    threshold: float,
    passed: bool,
    n: int,
    reason: str | None,
) -> dict[str, Any]:
    return {
        "gate": gate,
        "language": language,
        "task": task,
        "value": value,
        "threshold": threshold,
        "pass": passed,
        "n": n,
        "reason": reason,
    }


def _component(path: Path, run_root: Path, name: str) -> dict[str, Any]:
    try:
        relative = path.resolve().relative_to(run_root.resolve())
    except ValueError:
        relative = path
    return {"path": str(relative), "sha256": sha256_hex(path.read_bytes())}


def run_freeze(
    *,
    selections: Sequence[Path],
    split: Path,
    labels: Path,
    pairs: Path,
    tasks: Path,
    manifest: Mapping[str, Any],
    run_root: Path,
    run_id: str,
    signer: Callable[[bytes], str] | None = None,
    verifier: Callable[[bytes, str], bool] | None = None,
    clock: Callable[[], float] | None = None,
) -> dict[str, Any]:
    """Заморозка: связывает выбор, данные, код и настройки подписью хранителя."""
    events = EventLog(run_root, run_id=run_id, stage="freeze", clock=clock)
    events.event("start")
    if not selections:
        raise InvalidInputError("freeze needs at least one selection file")
    split_map = _split_map(split)
    task_rows = read_table(tasks, TASK_FIELDS)
    label_rows = read_table(labels, LABEL_FIELDS, LABEL_OPTIONAL)
    pair_rows = read_table(pairs, PAIR_FIELDS, PAIR_OPTIONAL)
    joined = _join_labels_to_pairs(label_rows, pair_rows, task_rows, split_map)
    test_items = sorted(item for item, split_name in joined.items() if split_name == "test")
    if test_items:
        raise IntegrityError(f"test labels exist before freeze: {test_items[:5]} (H10-D6a)")
    frozen_utc = _utc(clock)
    components: dict[str, Any] = {
        "selection": [_component(path, run_root, "selection") for path in selections],
        "split": _component(split, run_root, "split"),
        "manifest": {
            "git_commit": manifest.get("git_commit"),
            "patch_sha256": manifest.get("patch_sha256"),
            "lock_sha256": manifest.get("lock_sha256"),
            "protocol_sha256": manifest.get("protocol_sha256"),
            "prompts_sha256": manifest.get("prompts_sha256"),
            "source_registry_sha256": manifest.get("source_registry_sha256"),
            "models": manifest.get("models"),
            "analysis": manifest.get("analysis"),
        },
    }
    digest = canonical_sha256({"components": components, "frozen_utc": frozen_utc})
    sign = signer if signer is not None else _default_signer()
    verify = verifier if verifier is not None else _default_verifier()
    signature = sign(digest.encode("utf-8"))
    if not isinstance(signature, str) or not signature:
        raise IntegrityError("custodian signer produced no signature (H10-D6a freeze)")
    if not verify(digest.encode("utf-8"), signature):
        raise IntegrityError("custodian signature self-check failed (H10-D6a freeze)")
    payload: dict[str, Any] = {
        "schema": "H10.1",
        "run_id": run_id,
        "digest": digest,
        "scheme": FREEZE_SCHEME,
        "signature": signature,
        "signer": FREEZE_SIGNER,
        "frozen_utc": frozen_utc,
        "components": components,
    }
    _write_json_atomic(run_root / "freeze.json", payload)
    events.event("finish", digest=digest)
    return payload


def _custodian_key() -> bytes:
    path = os.environ.get("H10_CUSTODIAN_KEY_FILE")
    if not path:
        raise InvalidInputError(
            "freeze/test need H10_CUSTODIAN_KEY_FILE (64 hex chars) or an injected signer"
        )
    try:
        text = Path(path).read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise InvalidInputError(f"cannot read custodian key {path}: {exc}") from exc
    if len(text) != 64 or any(character not in "0123456789abcdef" for character in text):
        raise InvalidInputError(f"custodian key {path} must hold 64 hex characters")
    return bytes.fromhex(text)


def _default_signer() -> Callable[[bytes], str]:
    key = _custodian_key()

    def sign(digest: bytes) -> str:
        return hmac.new(key, digest, "sha256").hexdigest()

    return sign


def _default_verifier() -> Callable[[bytes, str], bool]:
    key = _custodian_key()

    def verify(digest: bytes, signature: str) -> bool:
        expected = hmac.new(key, digest, "sha256").hexdigest()
        return hmac.compare_digest(expected, signature)

    return verify


def _read_freeze(path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise IntegrityError(f"cannot read freeze {path}: {exc}") from exc
    if not isinstance(raw, dict) or raw.get("schema") != "H10.1":
        raise IntegrityError(f"freeze {path} is not an H10.1 object")
    return raw


def _verify_freeze_files(
    freeze: Mapping[str, Any], run_root: Path, current: Mapping[str, Path]
) -> None:
    components = freeze.get("components")
    if not isinstance(components, dict):
        raise IntegrityError("freeze has no components (H10-D6a)")
    for kind, path in current.items():
        recorded = components.get(kind)
        if not isinstance(recorded, dict) or recorded.get("sha256") != sha256_hex(
            path.read_bytes()
        ):
            raise IntegrityError(
                f"{kind} changed since freeze; a new revision is required (H10-D6a)"
            )


def run_test(
    *,
    freeze: Path,
    selections: Sequence[Path],
    labels: Path,
    pairs: Path,
    tasks: Path,
    split: Path,
    scores: Path,
    texts: Path,
    run_root: Path,
    run_id: str,
    verifier: Callable[[bytes, str], bool] | None = None,
    n_draws: int = 10_000,
    rng: np.random.Generator | None = None,
    clock: Callable[[], float] | None = None,
) -> dict[str, Any]:
    """Оценка замороженного выбора на test → ``results.json`` (D5b.3, D1)."""
    events = EventLog(run_root, run_id=run_id, stage="test", clock=clock)
    events.event("start")
    if not freeze.exists():
        raise IntegrityError(f"freeze file {freeze} is missing (no test access before freeze)")
    freeze_payload = _read_freeze(freeze)
    verify = verifier if verifier is not None else _default_verifier()
    digest = freeze_payload.get("digest")
    signature = freeze_payload.get("signature")
    if not isinstance(digest, str) or not isinstance(signature, str):
        raise IntegrityError("freeze digest or signature missing (H10-D6a)")
    if not verify(digest.encode("utf-8"), signature):
        raise IntegrityError("invalid freeze signature (H10-D6a)")
    _verify_freeze_files(
        freeze_payload,
        run_root,
        {"split": split},
    )
    for path in selections:
        recorded = next(
            (
                entry
                for entry in freeze_payload["components"]["selection"]
                if isinstance(entry, dict) and entry.get("sha256") == sha256_hex(path.read_bytes())
            ),
            None,
        )
        if recorded is None:
            raise IntegrityError(f"selection {path} changed since freeze (H10-D6a)")

    split_map = _split_map(split)
    task_rows = read_table(tasks, TASK_FIELDS)
    tasks_by_id = {str(row["task_id"]): row for row in task_rows}
    pair_rows = read_table(pairs, PAIR_FIELDS, PAIR_OPTIONAL)
    label_rows = read_table(labels, LABEL_FIELDS, LABEL_OPTIONAL)
    labels_by_item = {str(row["item_id"]): row for row in label_rows}
    score_rows = read_table(scores, SCORE_FIELDS, SCORE_OPTIONAL)
    text_rows = read_table(texts, TEXT_FIELDS)
    texts_by_id = {str(row["text_id"]): row for row in text_rows}

    rows_out: list[dict[str, Any]] = []
    parsed: list[dict[str, Any]] = []
    aux_rows: list[dict[str, Any]] = []
    for selection in selections:
        payload = read_selection(selection)
        parsed.append(payload)
        row, aux = _evaluate_row(
            selection=payload,
            tasks_by_id=tasks_by_id,
            split_map=split_map,
            pair_rows=pair_rows,
            labels_by_item=labels_by_item,
            score_rows=score_rows,
            texts_by_id=texts_by_id,
            n_draws=n_draws,
            rng=rng,
        )
        rows_out.append(row)
        aux_rows.append(aux)
    result: dict[str, Any] = {
        "schema": "H10.1",
        "run_id": run_id,
        "freeze_digest": digest,
        "n_draws": n_draws,
        "rows": rows_out,
    }
    h4 = _h4_transfer(parsed, aux_rows, n_draws, rng)
    if h4 is not None:
        result["H4"] = h4
    _write_json_atomic(run_root / "results.json", result)
    events.event("finish", rows=len(rows_out))
    return result


def _test_pairs_for(
    selection: Mapping[str, Any],
    tasks_by_id: Mapping[str, dict[str, Any]],
    split_map: Mapping[str, str],
    pair_rows: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    test_tasks = {
        task_id
        for task_id, task in tasks_by_id.items()
        if split_map.get(str(task["group_id"])) == "test"
        and task["language"] == selection["language"]
        and task["task"] == selection["task"]
        and task["target_bin"] == selection["bin"]
        and task["track"] == selection["track"]
    }
    return [row for row in pair_rows if row["status"] == "ok" and str(row["task_id"]) in test_tasks]


def _score_matrix(
    pair_ids: set[str], score_rows: Sequence[dict[str, Any]]
) -> dict[str, dict[str, float]]:
    from itersum.evaluation.h10.contracts import MODEL_BY_ID

    matrix: dict[str, dict[str, float]] = {}
    for row in score_rows:
        pair_id = str(row["pair_id"])
        if pair_id not in pair_ids or row["status"] != "ok":
            continue
        spec = MODEL_BY_ID.get(str(row["model"]))
        if spec is None:
            raise IntegrityError(f"unknown score model {row['model']!r} (test)")
        if row["revision"] != spec.revision:
            raise IntegrityError(f"revision mismatch for {row['model']!r} (test)")
        layer = row["layer"]
        mode = row["mode"]
        if not isinstance(layer, int) or isinstance(layer, bool):
            raise IntegrityError(f"invalid layer {layer!r} (test)")
        if not isinstance(mode, str):
            raise IntegrityError(f"invalid mode {mode!r} (test)")
        cid = f"{spec.key}:{layer}:{mode}"
        f1 = row["f1"]
        if not isinstance(f1, (int, float)) or isinstance(f1, bool) or not math.isfinite(float(f1)):
            raise IntegrityError(f"invalid f1 {f1!r} in scores (test)")
        matrix.setdefault(cid, {})[pair_id] = float(f1)
    return matrix


def _contrast_replicates(
    targets: Sequence[float],
    left: Sequence[float],
    right: Sequence[float],
    group_rows: Sequence[list[int]],
    indices: np.ndarray[Any, Any],
) -> np.ndarray[Any, Any]:
    """Реплики разности корреляций на одинаковых групповых розыгрышах (D5b.6)."""
    values = np.full(indices.shape[0], np.nan, dtype=np.float64)
    for draw_number, drawn in enumerate(indices):
        row_indices = [index for group in drawn for index in group_rows[int(group)]]
        left_values = [left[index] for index in row_indices]
        right_values = [right[index] for index in row_indices]
        target_values = [targets[index] for index in row_indices]
        r_left = pearson(target_values, left_values)
        r_right = pearson(target_values, right_values)
        if r_left is not None and r_right is not None:
            values[draw_number] = r_left - r_right
    return values


def _hypothesis(
    name: str,
    contrast: float | None,
    replicates: np.ndarray[Any, Any] | None,
    *,
    confirmatory: bool,
    delta: float,
    decision: str = "gain",
    reason: str | None = None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "contrast": contrast,
        "bounds": None,
        "n_replicates": int(len(replicates)) if replicates is not None else 0,
        "n_undefined": int(np.isnan(replicates).sum()) if replicates is not None else 0,
        "undefined_share": undefined_share(list(replicates)) if replicates is not None else 0.0,
        "confirmatory": confirmatory,
        "decision": "undefined",
        "reason": reason,
    }
    if contrast is None or replicates is None or not np.isfinite(replicates).any():
        return entry
    share = entry["undefined_share"]
    if confirmatory and share > 0.01:
        entry["decision"] = "invalid_confirmatory"
        entry["reason"] = "undefined_share_exceeds_1%"
        return entry
    lower, upper = interval(list(replicates), confirmatory=confirmatory)
    entry["bounds"] = [lower, upper]
    if decision == "gain":
        if lower > delta:
            entry["decision"] = "gain_supported"
        elif upper < delta:
            entry["decision"] = "gain_ruled_out"
        else:
            entry["decision"] = "inconclusive"
    elif decision == "loss":
        if lower > -delta:
            entry["decision"] = "acceptable"
        elif upper <= -delta:
            entry["decision"] = "loss"
        else:
            entry["decision"] = "inconclusive"
    entry["reason"] = reason
    return entry


def _evaluate_row(
    *,
    selection: Mapping[str, Any],
    tasks_by_id: Mapping[str, dict[str, Any]],
    split_map: Mapping[str, str],
    pair_rows: Sequence[dict[str, Any]],
    labels_by_item: Mapping[str, dict[str, Any]],
    score_rows: Sequence[dict[str, Any]],
    texts_by_id: Mapping[str, dict[str, Any]],
    n_draws: int,
    rng: np.random.Generator | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    from itersum.evaluation.h10.contracts import MODELS
    from itersum.evaluation.h10.selection import evaluate_test

    pairs = _test_pairs_for(selection, tasks_by_id, split_map, pair_rows)
    pair_ids = sorted({str(row["pair_id"]) for row in pairs})
    pair_task = {str(row["pair_id"]): str(row["task_id"]) for row in pairs}
    matrix = _score_matrix(set(pair_ids), score_rows)

    targets: dict[str, float] = {}
    missing_pairs = 0
    for pair_id in pair_ids:
        label = labels_by_item.get(pair_id)
        human = label.get("human") if label is not None else None
        if (
            label is None
            or label.get("status") != "ok"
            or not isinstance(human, (int, float))
            or isinstance(human, bool)
            or not math.isfinite(float(human))
        ):
            missing_pairs += 1
            continue
        targets[pair_id] = float(human)
    ordered_pairs = sorted(targets)

    modern_ref = parse_config(selection["modern"]) if selection["modern"] else None
    legacy_ref = parse_config(selection["legacy"]) if selection["legacy"] else None
    try:
        contrasts = evaluate_test(targets, matrix, modern_ref, legacy_ref)
    except InvalidInputError:
        contrasts = None

    modern_id = f"{modern_ref.key}:{modern_ref.layer}:{modern_ref.mode}" if modern_ref else None
    legacy_id = f"{legacy_ref.key}:{legacy_ref.layer}:{legacy_ref.mode}" if legacy_ref else None
    window_id = f"{modern_ref.key}:{modern_ref.layer}:window" if modern_ref else None
    prefix_id = f"{modern_ref.key}:{modern_ref.layer}:prefix" if modern_ref else None
    fixed: dict[str, float | None] = {}
    for cid in sorted(matrix):
        try:
            ref = parse_config(cid)
        except InvalidInputError:
            continue
        if ref.mode == "window" and ref.layer in MODELS[ref.key].fixed and cid != legacy_id:
            fixed[cid] = pearson(
                [targets[pair_id] for pair_id in ordered_pairs],
                [matrix[cid][pair_id] for pair_id in ordered_pairs],
            )

    # Ресемплинг целых групп с одинаковыми индексами для парных разностей.
    group_of_pair = {
        pair_id: str(tasks_by_id[pair_task[pair_id]]["group_id"]) for pair_id in ordered_pairs
    }
    group_ids = sorted({group_of_pair[pair_id] for pair_id in ordered_pairs})
    group_rows = [
        [
            ordered_pairs.index(pair_id)
            for pair_id in ordered_pairs
            if group_of_pair[pair_id] == group
        ]
        for group in group_ids
    ]
    target_values = [targets[pair_id] for pair_id in ordered_pairs]

    def column(cid: str | None) -> list[float] | None:
        if cid is None or cid not in matrix:
            return None
        if any(pair_id not in matrix[cid] for pair_id in ordered_pairs):
            return None
        return [matrix[cid][pair_id] for pair_id in ordered_pairs]

    modern_column = column(modern_id)
    legacy_column = column(legacy_id)
    window_column = column(window_id)
    prefix_column = column(prefix_id)
    hypotheses: dict[str, dict[str, Any]] = {}
    reason_map = contrasts.reasons if contrasts is not None else {}
    h1_replicates: np.ndarray[Any, Any] | None = None
    if len(group_ids) >= 2 and n_draws > 0:
        indices = draw_indices(len(group_ids), n_draws, rng)
        for name, left, right, confirmatory in (
            ("H1", modern_column, legacy_column, True),
            ("H2", modern_column, window_column, True),
            ("H3", window_column, prefix_column, False),
        ):
            if left is None or right is None:
                point = None
                replicates = None
            else:
                point = contrasts.contrasts.get(name) if contrasts is not None else None
                replicates = _contrast_replicates(target_values, left, right, group_rows, indices)
            hypotheses[name] = _hypothesis(
                name,
                point,
                replicates,
                confirmatory=confirmatory,
                delta=0.02,
                reason=reason_map.get(name),
            )
            if name == "H1":
                h1_replicates = replicates
    else:
        for name, confirmatory in (("H1", True), ("H2", True), ("H3", False)):
            hypotheses[name] = _hypothesis(
                name,
                contrasts.contrasts.get(name) if contrasts is not None else None,
                None,
                confirmatory=confirmatory,
                delta=0.02,
                reason=reason_map.get(name) or "one_component",
            )
    if selection["bin"] == "short":
        h1 = hypotheses["H1"]
        hypotheses["H5"] = _hypothesis(
            "H5",
            h1["contrast"],
            h1_replicates,
            confirmatory=False,
            delta=0.02,
            decision="loss",
            reason=h1["reason"],
        )

    # Пропуски ячеек среди оцениваемых конфигураций.
    evaluated = {cid for cid in (modern_id, legacy_id, window_id, prefix_id) if cid} | set(fixed)
    missing_cells = sum(
        1
        for cid in evaluated
        for pair_id in pair_ids
        if cid not in matrix or pair_id not in matrix[cid]
    )

    # Точность предпочтений D5b.4 (победившая современная конфигурация).
    by_task: dict[str, list[tuple[str, float, float]]] = {}
    for pair_id in ordered_pairs:
        if modern_id and modern_id in matrix and pair_id in matrix[modern_id]:
            by_task.setdefault(pair_task[pair_id], []).append(
                (pair_id, targets[pair_id], matrix[modern_id][pair_id])
            )
    accuracy = pair_level_accuracy(by_task) if by_task else None
    preference: dict[str, Any] = {}
    if accuracy is not None:
        preference = {
            "accuracy": accuracy.accuracy,
            "unique_best": accuracy.unique_best,
            "comparisons": accuracy.comparisons,
            "excluded_ties": accuracy.excluded_ties,
            "excluded_tie_share": accuracy.excluded_tie_share,
            "tasks": accuracy.tasks,
        }
    humans_all = [targets[pair_id] for pair_id in ordered_pairs]
    if modern_column is not None:
        f1s = [modern_column[ordered_pairs.index(pair_id)] for pair_id in ordered_pairs]
        preference["spearman"] = spearman_avg_ranks(humans_all, f1s)

    # Контроли D5b.5: отношение длин, Жаккар, TF-IDF (словарь — тексты языка).
    length_values: list[float] = []
    jaccard_values: list[float] = []
    groups_control: list[str] = []
    rows_control: list[tuple[str, str]] = []
    for pair_id in ordered_pairs:
        task = tasks_by_id[pair_task[pair_id]]
        reference = texts_by_id.get(str(task["reference_id"]))
        candidate = texts_by_id.get(str(pairs_by_pair_id(pair_rows)[pair_id]["candidate_id"]))
        if reference is None or candidate is None:
            continue
        ratio = length_ratio(len(str(reference["text"])), len(str(candidate["text"])))
        jaccard = word_jaccard(str(reference["text"]), str(candidate["text"]))
        if ratio is not None:
            length_values.append(ratio)
        if jaccard is not None:
            jaccard_values.append(jaccard)
        groups_control.append(group_of_pair[pair_id])
        rows_control.append((str(reference["text"]), str(candidate["text"])))
    dev_texts = sorted(
        {
            str(row["text"])
            for row in texts_by_id.values()
            if row["language"] == selection["language"]
        }
    )
    tfidf_values = tfidf_cosines(rows_control, dev_texts) if rows_control else []
    controls: dict[str, Any] = {
        "length_ratio": {
            "mean": statistics.fmean(length_values) if length_values else None,
            "by_group": grouped_means(length_values, groups_control),
        },
        "jaccard": {
            "mean": statistics.fmean(jaccard_values) if jaccard_values else None,
            "by_group": grouped_means(jaccard_values, groups_control),
        },
        "tfidf": {
            "mean": statistics.fmean([v for v in tfidf_values if v is not None])
            if any(v is not None for v in tfidf_values)
            else None,
        },
    }

    return {
        "track": selection["track"],
        "language": selection["language"],
        "task": selection["task"],
        "bin": selection["bin"],
        "panel": selection["panel"],
        "target": selection["target"],
        "modern": modern_id,
        "legacy": legacy_id,
        "r": {
            "modern": contrasts.r_modern if contrasts is not None else None,
            "legacy": contrasts.r_legacy if contrasts is not None else None,
            "window": contrasts.r_window if contrasts is not None else None,
            "prefix": contrasts.r_prefix if contrasts is not None else None,
        },
        "hypotheses": hypotheses,
        "fixed": fixed,
        "missing": {"pairs": missing_pairs, "cells": missing_cells},
        "n_pairs": len(ordered_pairs),
        "n_groups": len(group_ids),
        "preference": preference,
        "controls": controls,
    }, {
        "ordered_pairs": ordered_pairs,
        "matrix": matrix,
        "targets": target_values,
        "group_rows": group_rows,
        "group_ids": group_ids,
    }


def pairs_by_pair_id(pair_rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Карта pair_id → строка пар (для контролей)."""
    return {str(row["pair_id"]): row for row in pair_rows}


def _h4_transfer(
    parsed: Sequence[Mapping[str, Any]],
    aux_rows: Sequence[Mapping[str, Any]],
    n_draws: int,
    rng: np.random.Generator | None,
) -> dict[str, Any] | None:
    """Перенос B→A (D5c/H4): победитель B на тех же A-парах против победителя A.

    Контраст ``r(B→A) − r(A→A)`` на человеческих оценках A; интервалы —
    исследовательские 2.5/97.5 на одинаковых групповых розыгрышах; решение —
    по ε=0.02 (нижняя граница выше −ε — приемлемо). Возвращает None, если
    пар A и B нет.
    """
    a_index = {str(row["track"]): row for row in parsed if str(row["track"]) == "A"}
    entries: list[dict[str, Any]] = []
    for b_row in parsed:
        if str(b_row["track"]) != "B":
            continue
        a_row = a_index.get("A")
        if a_row is None or a_row["language"] != b_row["language"] or a_row["bin"] != b_row["bin"]:
            continue
        aux = aux_rows[next(i for i, row in enumerate(parsed) if row is a_row)]
        pairs = list(aux["ordered_pairs"])
        matrix = aux["matrix"]
        targets = list(aux["targets"])
        a_modern = str(a_row["modern"]) if a_row["modern"] else None
        b_modern = str(b_row["modern"]) if b_row["modern"] else None
        a_column = _complete_column(matrix, a_modern, pairs)
        b_column = _complete_column(matrix, b_modern, pairs)
        contrast: float | None = None
        reason: str | None = None
        if a_column is None or b_column is None:
            reason = "missing_cells"
        else:
            r_a = pearson(targets, a_column)
            r_b = pearson(targets, b_column)
            if r_a is None or r_b is None:
                reason = "constant_column"
            else:
                contrast = r_b - r_a
        replicates: np.ndarray[Any, Any] | None = None
        if (
            a_column is not None
            and b_column is not None
            and len(aux["group_ids"]) >= 2
            and n_draws > 0
        ):
            indices = draw_indices(len(aux["group_ids"]), n_draws, rng)
            replicates = _contrast_replicates(
                targets, b_column, a_column, aux["group_rows"], indices
            )
        entries.append(
            {
                "language": b_row["language"],
                "bin": b_row["bin"],
                "a_modern": a_modern,
                "b_modern": b_modern,
                "contrast": contrast,
                "hypothesis": _hypothesis(
                    "H4",
                    contrast,
                    replicates,
                    confirmatory=False,
                    delta=0.02,
                    decision="loss",
                    reason=reason,
                ),
            }
        )
    return {"entries": entries} if entries else None


def _complete_column(
    matrix: Mapping[str, Mapping[str, float]], cid: str | None, pairs: Sequence[str]
) -> list[float] | None:
    if cid is None or cid not in matrix:
        return None
    if any(pair not in matrix[cid] for pair in pairs):
        return None
    return [matrix[cid][pair] for pair in pairs]
