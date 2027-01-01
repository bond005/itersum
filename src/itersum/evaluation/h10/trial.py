"""H10-D6a milestone 4: translator trial on ten QIDs (both directions).

Пробный прогон D6a §Pilot.1: два закреплённых переводчика из разных
не-судейских семейств переводят одни и те же десять QID в обоих направлениях
(переиспользуется этап ``translate`` с ``every_nth=1``). Считаются принятые
переводы по разборам ``translation_check`` (соединение через ``pairs``), полная
стоимость попыток по семейству и рекомендация основного переводчика: больше
принятых → ниже стоимость → меньше ID. Требование — ≥ 18 из 20 принятых до
исправления; исправления с дефект-листом выполняет повторный проход
``translate``. Без подходящего кандидата — ``NoEligibleChoiceError`` (код 5),
ветка B останавливается. Рекомендацию закрепляет руководитель в следующей
ревизии пилотного манифеста.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from itersum.evaluation.h10.errors import InvalidInputError, NoEligibleChoiceError
from itersum.evaluation.h10.logs import EventLog
from itersum.evaluation.h10.stages import run_translate
from itersum.evaluation.h10.tables import PAIR_FIELDS, PAIR_OPTIONAL, read_table

TRIAL_THRESHOLD = 18
TRIAL_TOTAL = 20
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
ATTEMPT_OPTIONAL = ("run_id", "utc")


def run_trial(
    *,
    tasks: Path,
    texts: Path,
    split: Path,
    sources: Path,
    run_root: Path,
    run_id: str,
    providers: Mapping[str, Any],
    prompts: Mapping[str, Any],
    budget: Any,
    sleep: Callable[[float], None] | None = None,
    clock: Callable[[], float] | None = None,
) -> dict[str, Any]:
    """Пробный прогон переводчиков → ``trial.json`` (D6a §Pilot.1)."""
    events = EventLog(run_root, run_id=run_id, stage="trial", clock=clock)
    events.event("start")
    if set(providers) != {"primary", "second"}:
        raise InvalidInputError("trial needs exactly primary and second translators")
    family_by_name: dict[str, str] = {}
    for name, provider in sorted(providers.items()):
        spec = getattr(provider, "spec", None)
        if spec is None or getattr(spec, "role", None) != "translator":
            raise InvalidInputError(f"trial provider {name!r} is not a translator")
        family_by_name[name] = str(spec.family)
    counts = run_translate(
        tasks=tasks,
        texts=texts,
        split=split,
        sources=sources,
        run_root=run_root,
        run_id=run_id,
        providers=providers,
        every_nth=1,
        prompts=prompts,
        budget=budget,
        sleep=sleep,
        clock=clock,
    )
    pair_rows = read_table(run_root / "pairs.jsonl", PAIR_FIELDS, PAIR_OPTIONAL)
    review_rows = read_table(
        run_root / "reviews.jsonl", REVIEW_FIELDS, REVIEW_OPTIONAL
    )
    attempts_path = run_root / "attempts.jsonl"
    attempt_rows = (
        read_table(attempts_path, ATTEMPT_FIELDS, ATTEMPT_OPTIONAL)
        if attempts_path.exists()
        else []
    )
    pair_by_id = {str(row["pair_id"]): row for row in pair_rows}
    translation_pairs = [
        row for row in pair_rows if row["variant"] == "translation"
    ]

    families = sorted(set(family_by_name.values()))
    accepted = {family: 0 for family in families}
    total = {family: 0 for family in families}
    cost = {family: 0.0 for family in families}
    for row in translation_pairs:
        family = str(row["origin"])
        if family in total:
            total[family] += 1
    seen_reviews: set[str] = set()
    for review in review_rows:
        if review["kind"] != "translation_check" or review["status"] != "ok":
            continue
        review_id = str(review["review_id"])
        if review_id in seen_reviews:
            continue  # оба переводчика дают одинаковый текст и один разбор
        seen_reviews.add(review_id)
        item = str(review["item_id"])
        matched = sorted(
            {
                str(pair["origin"])
                for pair in translation_pairs
                if str(pair.get("candidate_id")) == item
                and str(pair["origin"]) in accepted
            }
        )
        if not matched:
            pair = pair_by_id.get(item)
            if pair is not None and str(pair["origin"]) in accepted:
                matched = [str(pair["origin"])]
        for family in matched:
            accepted[family] += 1
    for attempt in attempt_rows:
        key = str(attempt.get("key", ""))
        parts = key.split(":")
        if len(parts) >= 2 and parts[1] in cost:
            value = attempt.get("cost")
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                cost[parts[1]] += float(value)

    rows: list[dict[str, Any]] = sorted(
        (
            {
                "family": family,
                "accepted": accepted[family],
                "total": total[family],
                "cost": cost[family],
                "qualifies": total[family] == TRIAL_TOTAL
                and accepted[family] >= TRIAL_THRESHOLD,
            }
            for family in families
        ),
        key=lambda row: str(row["family"]),
    )
    qualifying = [row for row in rows if row["qualifies"]]
    qualifying.sort(
        key=lambda row: (
            -int(row["accepted"]),
            float(row["cost"]),
            str(row["family"]),
        )
    )
    recommendation = str(qualifying[0]["family"]) if qualifying else None
    payload: dict[str, Any] = {
        "schema": "H10.1",
        "run_id": run_id,
        "threshold": TRIAL_THRESHOLD,
        "required_total": TRIAL_TOTAL,
        "pending": int(counts.get("rows_pending", 0)),
        "families": rows,
        "recommendation": recommendation,
    }
    tmp = run_root / "trial.json.tmp"
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    tmp.replace(run_root / "trial.json")
    events.event("finish", recommendation=recommendation)
    if recommendation is None:
        raise NoEligibleChoiceError("no translator qualifies (H10-D6a trial)")
    return payload
