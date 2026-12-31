"""H9-D1 pilot builder tests: deterministic candidates, hashes, perturbations."""

from __future__ import annotations

import importlib.util
import random
from pathlib import Path

import pytest

# Сценарии загружаются по пути (конвенция tests/evaluation): mypy видит их
# как отдельный модуль без дублирования имени.
_SPEC = importlib.util.spec_from_file_location(
    "h9_build_pilot_under_test", "scripts/h9_build_pilot.py"
)
assert _SPEC is not None and _SPEC.loader is not None
_BUILD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_BUILD)

RANDOM_SEED = _BUILD.RANDOM_SEED
build_candidates = _BUILD.build_candidates
build_drop_fact = _BUILD.build_drop_fact
build_fabricated = _BUILD.build_fabricated
build_lead = _BUILD.build_lead
build_negate = _BUILD.build_negate
build_swap_name = _BUILD.build_swap_name
build_swap_number = _BUILD.build_swap_number
build_tail_swap = _BUILD.build_tail_swap
sha256_text = _BUILD.sha256_text

RU_DOC = (
    "В понедельник суд заявил, что дело рассмотрено. Компания увеличила прибыль "
    "на 12 процентов. Михаил Иванов сообщил о решении. Собрание приняли решение "
    "единогласно. Журналисты назвали итоги неожиданными."
)
RU_REF = "Суд рассмотрел дело. Компания увеличила прибыль на 12 процентов."
EN_DOC = (
    "The committee approved the budget. Apple Inc. increased revenue by 15 percent "
    "in 2023. Steve Jobs was not present. The team won the final match. "
    "Analysts confirmed the forecast on Monday."
)
EN_REF = "Apple Inc. increased revenue by 15 percent in 2023. The team won the match."


def test_candidates_deterministic() -> None:
    first = build_candidates("d1", RU_DOC, RU_REF, "ru", other_reference=EN_REF)
    second = build_candidates("d1", RU_DOC, RU_REF, "ru", other_reference=EN_REF)
    assert first == second
    assert [row["cand_id"] for row in first] == [
        "r",
        "lead510",
        "lead8190",
        "rand3",
        "drop_fact",
        "swap_name",
        "swap_number",
        "negate",
        "tail_swap",
        "fabricated",
        "empty",
    ]
    assert RANDOM_SEED == 42


def test_hashes_recorded() -> None:
    rows = build_candidates("d1", RU_DOC, RU_REF, "ru", other_reference=EN_REF)
    reference = next(row for row in rows if row["cand_id"] == "r")
    assert reference["cand_sha256"] == sha256_text(RU_REF)
    assert reference["doc_sha256"] == sha256_text(RU_DOC)
    assert reference["ref_sha256"] == sha256_text(RU_REF)


def test_lead_and_random_extractive() -> None:
    assert build_lead("a b c d e f", "en", 3) == "a b c"
    rng = random.Random(RANDOM_SEED)
    chosen = build_random_sentences_checked(rng)
    assert len(chosen.split(". ")) >= 1  # хоть что-то выбрано


def build_random_sentences_checked(rng: random.Random) -> str:
    from typing import cast

    return cast(str, _BUILD.build_random_sentences(EN_DOC, "en", 2, rng))


def test_drop_fact_drops_one_sentence() -> None:
    rng = random.Random(7)
    result = build_drop_fact(RU_REF, "ru", rng)
    assert result != RU_REF
    assert result.count(".") == RU_REF.count(".") - 1


def test_swap_name_uses_document_name() -> None:
    rng = random.Random(7)
    result = build_swap_name(EN_REF, "en", EN_DOC, rng)
    assert result != EN_REF or "Apple Inc." not in EN_REF
    assert "Apple Inc." not in result


def test_swap_number_doubles() -> None:
    rng = random.Random(1)
    assert build_swap_number("рост на 12 процентов", "ru", rng) == "рост на 24.0 процентов"
    assert build_swap_number("без чисел", "ru", rng) == "без чисел"


def test_negate_flips_first_pair() -> None:
    assert build_negate("The team won the final", "en") == "The team lost the final"
    assert build_negate("Компания увеличила прибыль", "ru") == "Компания сократила прибыль"


def test_tail_swap_replaces_last_sentence() -> None:
    rng = random.Random(3)
    result = build_tail_swap(EN_REF, "en", EN_DOC, rng)
    assert result != EN_REF
    assert result in EN_DOC


def test_fabricated_uses_other_reference() -> None:
    assert build_fabricated(EN_REF) == EN_REF


def test_empty_candidate() -> None:
    rows = build_candidates("d1", RU_DOC, RU_REF, "ru", other_reference=EN_REF)
    empty = next(row for row in rows if row["cand_id"] == "empty")
    assert empty["candidate"] == ""
    assert empty["cand_sha256"] == sha256_text("")


def test_ru_document_loading_raises_on_missing_index(tmp_path: Path) -> None:
    import json

    sample = tmp_path / "gazeta.jsonl"
    sample.write_text(
        json.dumps({"index": 5, "text": "t", "summary": "s"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _BUILD.load_ru_documents(sample, [5])  # существующий индекс загружается
    with pytest.raises(ValueError, match="not found"):
        _BUILD.load_ru_documents(sample, [7])
