"""H10-D4c: калибровочная панель — формы асессорам и приём ответов.

``build_panel`` собирает по одному CSV на читателя с нейтральными
идентификаторами ``form_id`` (настоящие ``pair_id``/``comparison_id`` в формы
не попадают; соответствие хранит закрытый ``panel/mapping.json``), случайным
порядком сторон на объект, маскировкой явных идентификаторов генераторов
(подстановки — в ``lineage.jsonl``) и повторной десятой частью под свежими
ID для контроля стабильности. ``ingest_panel`` принимает заполненные формы
и дописывает в ``reviews.jsonl`` строки ``kind="human"``: основные ответы с
``view=0``, повторы — с ``view=99`` (агрегация берёт первые два по ``view``,
повторы в основной человеческий балл не входят). Идемпотентно по
``review_id``; тот же идентификатор с другим содержимым — нарушение
целостности. Пары с наибольшими расхождениями модельных судей помечаются в
маппинге флагом ``disagreement`` (исключаются из оценок согласия).
"""

from __future__ import annotations

import csv
import json
import random
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from itersum.evaluation.h10.canonical import canonical_sha256
from itersum.evaluation.h10.errors import IntegrityError, InvalidInputError
from itersum.evaluation.h10.stages import (
    COMPARISON_FIELDS,
    LINEAGE_FIELDS,
    PAIR_FIELDS,
    PAIR_OPTIONAL,
    REVIEW_FIELDS,
    REVIEW_OPTIONAL,
    TASK_FIELDS,
    TEXT_FIELDS,
)
from itersum.evaluation.h10.tables import read_table

PANEL_COLUMNS = (
    "form_id",
    "track",
    "order",
    "instruction",
    "text_a",
    "text_b",
    "text_anchor",
    "text_left",
    "text_right",
    "score",
    "coverage",
    "support",
    "choice",
    "omissions",
    "contradictions",
    "additions",
    "evidence",
    "reason",
)

C_CHOICES = ("left", "right", "tie", "insufficient")
REPEAT_VIEW = 99
MAPPING_NAME = "mapping.json"


def _mask(masker: Callable[[str], tuple[str, bool]] | None, text: str) -> tuple[str, bool]:
    if masker is None:
        return text, False
    return masker(text)


def build_panel(
    run_root: Path,
    *,
    readers: Sequence[str] = ("h1", "h2"),
    seed: int = 42,
    repeat_ratio: float = 0.1,
    mask_fn: Callable[[str], tuple[str, bool]] | None = None,
    max_disagreements: int = 10,
) -> dict[str, int]:
    """Собрать формы калибровочной панели в ``panel/`` корня прогона.

    Возвращает счётчики ``items``, ``forms``, ``repeats``, ``masked``,
    ``disagreements``. Записывает ``panel/forms/<reader>.csv``,
    ``panel/mapping.json`` и дописывает маскировочные строки lineage.
    """
    pairs_path = run_root / "pairs.jsonl"
    comparisons_path = run_root / "comparisons.jsonl"
    tasks_path = run_root / "tasks.jsonl"
    texts_path = run_root / "texts.jsonl"
    if not pairs_path.exists():
        raise InvalidInputError(f"missing table {pairs_path}")
    pair_rows = read_table(pairs_path, PAIR_FIELDS, PAIR_OPTIONAL)
    comparison_rows = (
        read_table(comparisons_path, COMPARISON_FIELDS, ())
        if comparisons_path.exists()
        else []
    )
    task_rows = read_table(tasks_path, TASK_FIELDS, ())
    text_rows = read_table(texts_path, TEXT_FIELDS, ())
    tasks_by_id = {str(row["task_id"]): row for row in task_rows}
    texts_by_id = {str(row["text_id"]): row for row in text_rows}

    items: list[dict[str, Any]] = []
    for pair in pair_rows:
        if pair["status"] != "ok":
            continue
        task = tasks_by_id.get(str(pair["task_id"]))
        if task is None or task["track"] != "A":
            continue
        reference = texts_by_id.get(str(task["reference_id"]))
        candidate = texts_by_id.get(str(pair["candidate_id"]))
        if reference is None or candidate is None:
            raise InvalidInputError(f"panel: missing texts for pair {pair['pair_id']!r}")
        items.append(
            {
                "item_id": str(pair["pair_id"]),
                "track": "ab",
                "variant": str(pair["variant"]),
                "instruction": str(task["instruction"]),
                "reference": str(reference["text"]),
                "candidate": str(candidate["text"]),
            }
        )
    for comparison in comparison_rows:
        task = tasks_by_id.get(str(comparison["task_id"]))
        if task is None or task["track"] != "C":
            raise InvalidInputError(
                f"panel: task missing or not C for comparison {comparison['comparison_id']!r}"
            )
        anchor = texts_by_id.get(str(task["reference_id"]))
        left = next(
            (
                texts_by_id.get(str(p["candidate_id"]))
                for p in pair_rows
                if str(p["pair_id"]) == str(comparison["left_pair"])
            ),
            None,
        )
        right = next(
            (
                texts_by_id.get(str(p["candidate_id"]))
                for p in pair_rows
                if str(p["pair_id"]) == str(comparison["right_pair"])
            ),
            None,
        )
        if anchor is None or left is None or right is None:
            raise InvalidInputError(
                f"panel: missing texts for comparison {comparison['comparison_id']!r}"
            )
        items.append(
            {
                "item_id": str(comparison["comparison_id"]),
                "track": "c",
                "variant": "c",
                "instruction": str(task["instruction"]),
                "anchor": str(anchor["text"]),
                "left": str(left["text"]),
                "right": str(right["text"]),
            }
        )
    if not items:
        raise InvalidInputError("panel: no ok A pairs or C comparisons to rate")
    items.sort(key=lambda entry: str(entry["item_id"]))

    disagreements = _top_disagreements(run_root, max_disagreements)
    if repeat_ratio > 0:
        step = max(1, int(round(1.0 / repeat_ratio)))
        repeated = {
            entry["item_id"] for index, entry in enumerate(items) if index % step == 0
        }
    else:
        repeated = set()

    panel_dir = run_root / "panel"
    forms_dir = panel_dir / "forms"
    forms_dir.mkdir(parents=True, exist_ok=True)
    mapping: dict[str, dict[str, Any]] = {}
    masked = 0
    lineage_rows = _read_lineage(run_root)
    lineage_ids = {str(row["item_id"]) for row in lineage_rows}

    for reader in readers:
        rng = random.Random(f"{seed}:{reader}")
        form_id_counter = 0
        rows: list[dict[str, str]] = []
        for entry in items:
            form_id_counter += 1
            form_id = f"{reader}-{form_id_counter:04d}"
            rows.append(_form_row(entry, form_id, rng, mask_fn, mapping, reader))
            if entry["item_id"] in repeated:
                form_id_counter += 1
                repeat_id = f"{reader}-{form_id_counter:04d}"
                rows.append(_form_row(entry, repeat_id, rng, mask_fn, mapping, reader))
                mapping[repeat_id]["repeat"] = True
        path = forms_dir / f"{reader}.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(PANEL_COLUMNS))
            writer.writeheader()
            for row in rows:
                writer.writerow(row)

    for entry in items:
        masked_text, compromised = _mask(mask_fn, entry.get("candidate", ""))
        if masked_text != entry.get("candidate", ""):
            masked += 1
            row_id = canonical_sha256(["mask", entry["item_id"], "panel"])
            if row_id not in lineage_ids:
                lineage_ids.add(row_id)
                lineage_rows.append(
                    {
                        "item_id": row_id,
                        "parent_ids": [entry["item_id"]],
                        "operation": "mask",
                        "flags": ["masked"]
                        + (["compromised_blinding"] if compromised else []),
                    }
                )
    if masked:
        _write_lineage(run_root, lineage_rows)

    (panel_dir / MAPPING_NAME).write_text(
        json.dumps(
            {"readers": list(readers), "seed": seed, "mapping": mapping},
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "items": len(items),
        "forms": len(readers),
        "repeats": len(repeated) * len(readers),
        "masked": masked,
        "disagreements": len(disagreements),
    }


def _form_row(
    entry: Mapping[str, Any],
    form_id: str,
    rng: random.Random,
    mask_fn: Callable[[str], tuple[str, bool]] | None,
    mapping: dict[str, dict[str, Any]],
    reader: str,
) -> dict[str, str]:
    base = {
        "form_id": form_id,
        "track": str(entry["track"]),
        "order": "",
        "instruction": str(entry["instruction"]),
        "text_a": "",
        "text_b": "",
        "text_anchor": "",
        "text_left": "",
        "text_right": "",
        "score": "",
        "coverage": "",
        "support": "",
        "choice": "",
        "omissions": "",
        "contradictions": "",
        "additions": "",
        "evidence": "",
        "reason": "",
    }
    if entry["track"] == "ab":
        candidate, _ = _mask(mask_fn, str(entry["candidate"]))
        if rng.random() < 0.5:
            base["order"] = "RC"
            base["text_a"], base["text_b"] = str(entry["reference"]), candidate
        else:
            base["order"] = "CR"
            base["text_a"], base["text_b"] = candidate, str(entry["reference"])
        mapping[form_id] = {
            "item_id": str(entry["item_id"]),
            "track": "ab",
            "variant": str(entry["variant"]),
            "order": base["order"],
            "repeat": False,
            "reader": reader,
        }
    else:
        left_text, _ = _mask(mask_fn, str(entry["left"]))
        right_text, _ = _mask(mask_fn, str(entry["right"]))
        if rng.random() < 0.5:
            base["order"] = "LR"
            base["text_left"], base["text_right"] = left_text, right_text
        else:
            base["order"] = "RL"
            base["text_left"], base["text_right"] = right_text, left_text
        base["text_anchor"] = str(entry["anchor"])
        mapping[form_id] = {
            "item_id": str(entry["item_id"]),
            "track": "c",
            "variant": "c",
            "order": base["order"],
            "repeat": False,
            "reader": reader,
        }
    return base


def _top_disagreements(run_root: Path, limit: int) -> set[str]:
    """Пары с наибольшими расхождениями модельных судей (D4c)."""
    labels_path = run_root / "labels.jsonl"
    if not labels_path.exists() or limit <= 0:
        return set()
    rows = []
    for line in labels_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("mistral") is not None and row.get("glm") is not None:
            rows.append((abs(float(row["mistral"]) - float(row["glm"])), str(row["item_id"])))
    rows.sort(reverse=True)
    return {item_id for _diff, item_id in rows[:limit]}


def _read_lineage(run_root: Path) -> list[dict[str, Any]]:
    path = run_root / "lineage.jsonl"
    if not path.exists():
        return []
    return read_table(path, LINEAGE_FIELDS, ())


def _write_lineage(run_root: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path = run_root / "lineage.jsonl"
    tmp = path.with_suffix(".jsonl.tmp")
    tmp.write_text(
        "".join(json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    tmp.replace(path)


def _load_mapping(run_root: Path) -> tuple[list[str], dict[str, dict[str, Any]]]:
    path = run_root / "panel" / MAPPING_NAME
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise InvalidInputError(f"cannot read panel mapping {path}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("mapping"), dict):
        raise InvalidInputError(f"invalid panel mapping {path}")
    return list(data.get("readers") or []), {
        str(key): value for key, value in data["mapping"].items()
    }


def ingest_panel(
    run_root: Path,
    reader: str,
    form: Path,
    *,
    clock: Callable[[], float] | None = None,
) -> dict[str, int]:
    """Принять заполненную форму читателя в ``reviews.jsonl`` (kind="human").

    Возвращает ``rows``, ``added``, ``skipped``, ``repeats``. Повторы получают
    ``view=99`` и в основной человеческий балл агрегации не входят.
    """
    del clock  # приём форм не пишет события; журнал ведёт вызывающая сторона
    _readers, mapping = _load_mapping(run_root)
    rows: list[dict[str, Any]] = []
    seen_forms: set[str] = set()
    try:
        with form.open("r", encoding="utf-8", newline="") as handle:
            for number, raw in enumerate(csv.DictReader(handle), 2):
                form_id = (raw.get("form_id") or "").strip()
                if not form_id:
                    raise InvalidInputError(f"{form}:{number}: empty form_id")
                if form_id in seen_forms:
                    raise InvalidInputError(f"{form}:{number}: duplicate form_id {form_id!r}")
                seen_forms.add(form_id)
                meta = mapping.get(form_id)
                if meta is None:
                    raise InvalidInputError(f"{form}:{number}: unknown form_id {form_id!r}")
                if str(meta.get("reader")) != reader:
                    raise InvalidInputError(
                        f"{form}:{number}: form {form_id!r} belongs to reader "
                        f"{meta.get('reader')!r}, not {reader!r}"
                    )
                rows.append(
                    _review_row(raw, meta, number, repeat=bool(meta.get("repeat")))
                )
    except csv.Error as exc:
        raise InvalidInputError(f"invalid CSV in {form}: {exc}") from exc
    if not rows:
        raise InvalidInputError(f"{form}: no rows to ingest")

    reviews_path = run_root / "reviews.jsonl"
    existing: dict[str, dict[str, Any]] = {}
    if reviews_path.exists():
        for row in read_table(reviews_path, REVIEW_FIELDS, REVIEW_OPTIONAL):
            existing[str(row["review_id"])] = row
    added = 0
    skipped = 0
    repeats = 0
    out = [dict(row) for row in existing.values()]
    for row in rows:
        key = str(row["review_id"])
        if key in existing:
            if [dict(existing[key])] != [row]:
                raise IntegrityError(
                    f"review_id {key!r} exists with different content (H10-D4a)"
                )
            skipped += 1
            continue
        existing[key] = dict(row)
        out.append(dict(row))
        added += 1
        if row["view"] == REPEAT_VIEW:
            repeats += 1
    out.sort(key=lambda row: str(row["review_id"]))
    tmp = reviews_path.with_suffix(".jsonl.tmp")
    tmp.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in out),
        encoding="utf-8",
    )
    tmp.replace(reviews_path)
    return {"rows": len(rows), "added": added, "skipped": skipped, "repeats": repeats}


def _review_row(
    raw: Mapping[str, str], meta: Mapping[str, Any], number: int, *, repeat: bool
) -> dict[str, Any]:
    track = str(meta["track"])
    order = str(meta["order"])
    item_id = str(meta["item_id"])
    variant = str(meta["variant"])
    reason = (raw.get("reason") or "").strip()
    if not reason:
        raise InvalidInputError(f"form:{number}: empty reason")
    row: dict[str, Any] = {
        "review_id": canonical_sha256(
            ["review", item_id, str(meta["reader"]), "human", variant, order]
            + (["repeat"] if repeat else [])
        ),
        "item_id": item_id,
        "reviewer_id": str(meta["reader"]),
        "kind": "human",
        "view": REPEAT_VIEW if repeat else 0,
        "order": order,
        "status": "ok",
        "reason": reason,
    }
    if track == "ab":
        score_text = (raw.get("score") or "").strip()
        try:
            score = int(score_text)
        except ValueError as exc:
            raise InvalidInputError(f"form:{number}: invalid score {score_text!r}") from exc
        if score < 0 or score > 10:
            raise InvalidInputError(f"form:{number}: score {score} outside 0..10")
        row["score"] = score
        for field in ("coverage", "support"):
            value = (raw.get(field) or "").strip()
            if not value:
                continue
            try:
                parsed = int(value)
            except ValueError as exc:
                raise InvalidInputError(f"form:{number}: invalid {field} {value!r}") from exc
            if parsed < 0 or parsed > 10:
                raise InvalidInputError(f"form:{number}: {field} {parsed} outside 0..10")
            row[field] = parsed
        quotes = [q.strip() for q in _split_quotes(raw.get("omissions"))]
        if quotes:
            row["evidence"] = [{"kind": "omission", "quote": q} for q in quotes]
        quotes = [q.strip() for q in _split_quotes(raw.get("contradictions"))]
        if quotes:
            row.setdefault("evidence", []).extend(
                {"kind": "contradiction", "quote": q} for q in quotes
            )
        quotes = [q.strip() for q in _split_quotes(raw.get("additions"))]
        if quotes:
            row.setdefault("evidence", []).extend(
                {"kind": "addition", "quote": q} for q in quotes
            )
    else:
        choice = (raw.get("choice") or "").strip()
        if choice not in C_CHOICES:
            raise InvalidInputError(f"form:{number}: invalid choice {choice!r}")
        row["choice"] = choice
        quotes = [q.strip() for q in _split_quotes(raw.get("evidence"))]
        if choice in ("left", "right") and not quotes:
            raise InvalidInputError(f"form:{number}: decisive choice needs evidence quotes")
        if quotes:
            row["evidence"] = [{"kind": "support", "quote": q} for q in quotes]
    return row


def _split_quotes(value: str | None) -> list[str]:
    return [part for part in (value or "").split(" | ") if part.strip()]
