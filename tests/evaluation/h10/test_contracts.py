"""H10-D6a: D5a model table, config IDs and manifest validation."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from tests.evaluation.h10.conftest import valid_manifest, write_manifest

from itersum.evaluation.h10.contracts import (
    MODELS,
    manifest_problems,
    parse_config,
    validate_manifest,
)
from itersum.evaluation.h10.errors import InvalidInputError

GTE_REV = "9bbca17d9273fd0d03d5725c7a4b0f6b45142062"
BGE_REV = "5617a9f61b028005a4858fdac845db406aefb181"
MBERT_REV = "3f076fdb1ab68d5b2880cb87a0886f315b8146f8"
XLMR_REV = "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089"
MNLI_REV = "2a8f12d27941090092df78e4ba6f0928eb5eac98"
ROSBERTA_REV = "89fb1651989adbb1cfcfdedafd7d102951ad0555"


def test_model_table_matches_h10_d5a() -> None:
    assert MODELS["gte"].model_id == "Alibaba-NLP/gte-multilingual-base"
    assert MODELS["gte"].revision == GTE_REV
    assert MODELS["gte"].limit == 8192
    assert MODELS["gte"].modern is True
    assert MODELS["bge"].revision == BGE_REV
    assert MODELS["bge"].layers == (1, 24)
    assert MODELS["bge"].modern is True
    assert MODELS["mbert"].revision == MBERT_REV
    assert MODELS["mbert"].fixed == (6, 9)
    assert MODELS["xlmr"].revision == XLMR_REV
    assert MODELS["xlmr"].fixed == (6,)
    assert MODELS["mnli"].revision == MNLI_REV
    assert MODELS["mnli"].fixed == (19,)
    assert MODELS["mnli"].languages == ("en",)
    assert MODELS["rosberta"].revision == ROSBERTA_REV
    assert MODELS["rosberta"].fixed == (20,)
    assert MODELS["rosberta"].languages == ("ru",)
    for key in ("mbert", "xlmr", "mnli", "rosberta"):
        assert MODELS[key].limit == 512
        assert MODELS[key].modern is False


def test_parse_config_accepts_valid_ids() -> None:
    ref = parse_config("gte:8:full")
    assert (ref.key, ref.layer, ref.mode) == ("gte", 8, "full")
    assert ref.revision == GTE_REV
    assert parse_config("mnli:19:window").modern is False
    assert parse_config("bge:24:prefix").modern is True


def test_parse_config_rejections() -> None:
    for bad in (
        "foo:1:window",  # модель вне таблицы D5a
        "gte:13:full",  # слой вне диапазона
        "gte:0:full",  # слой вложений исключён
        "gte:x:full",  # нецелый слой
        "gte:8:everything",  # неизвестный режим
        "mbert:9:full",  # full только для современных моделей
        "mbert:9:prefix",  # prefix только для современных моделей
        "mnli:19:full",
        "gte:8",  # неполный идентификатор
        "gte:8:full:extra",
    ):
        with pytest.raises(InvalidInputError):
            parse_config(bad)


def test_manifest_valid_passes() -> None:
    validate_manifest(valid_manifest())


def test_manifest_unknown_field() -> None:
    manifest = valid_manifest()
    manifest["unexpected"] = 1
    assert any("unexpected" in p for p in manifest_problems(manifest))
    with pytest.raises(InvalidInputError):
        validate_manifest(manifest)


def test_manifest_missing_field() -> None:
    manifest = valid_manifest()
    del manifest["budget"]
    assert any("budget" in p for p in manifest_problems(manifest))


def test_manifest_bad_phase_and_seed() -> None:
    manifest = valid_manifest()
    manifest["phase"] = "production"
    problems = manifest_problems(manifest)
    assert any("phase" in p for p in problems)
    manifest = valid_manifest()
    manifest["seed"] = "42"  # строка не приводится к числу
    assert any("seed" in p for p in manifest_problems(manifest))


def test_manifest_incompatible_revision() -> None:
    manifest = valid_manifest()
    manifest["models"] = [
        {
            "role": "encoder",
            "family": "bert",
            "id": "bert-base-multilingual-cased",
            "provider": "local",
            "context_cap": 512,
            "output_cap": 512,
            "price": 0.0,
            "revision": "deadbeef",
        }
    ]
    assert any("revision" in p for p in manifest_problems(manifest))
    manifest["models"][0]["revision"] = MBERT_REV
    validate_manifest(manifest)


def test_manifest_missing_caps() -> None:
    manifest = valid_manifest()
    manifest["budget"] = {"currency": "usd", "ceiling": 10.0, "concurrency": 1}
    problems = manifest_problems(manifest)
    assert any("input_token_cap" in p for p in problems)
    assert any("output_token_cap" in p for p in problems)


def test_manifest_unapproved_external_expenditure() -> None:
    manifest = valid_manifest()
    manifest["models"] = [
        {
            "role": "judge",
            "family": "mistral",
            "id": "mistralai/Mistral-Small-4-119B-2603",
            "provider": "api",
            "context_cap": 131072,
            "output_cap": 4096,
            "price": 1.5,
        }
    ]
    problems = manifest_problems(manifest)
    assert any("approval" in p or "ceiling" in p for p in problems)
    manifest["budget"]["ceiling"] = 100.0
    manifest["approval"]["authorization"] = "ref-1"
    manifest["approval"]["permitted"] = ["generate", "judge"]
    validate_manifest(manifest)


def test_manifest_reduced_mode_rejected() -> None:
    manifest = valid_manifest()
    manifest["analysis"]["reduced"] = True
    assert any("reduced" in p for p in manifest_problems(manifest))


def test_manifest_analysis_configs_parsed() -> None:
    manifest = valid_manifest()
    manifest["analysis"]["models"] = ["foo:1:window"]
    assert any("models" in p for p in manifest_problems(manifest))


def test_manifest_hashes_are_hex() -> None:
    manifest = valid_manifest()
    manifest["patch_sha256"] = "zz"
    assert any("patch_sha256" in p for p in manifest_problems(manifest))
    manifest = valid_manifest()
    manifest["git_commit"] = "abc"
    assert any("git_commit" in p for p in manifest_problems(manifest))


def test_manifest_roundtrip_through_file(tmp_path: Path) -> None:
    path = write_manifest(tmp_path, valid_manifest())
    data = json.loads(path.read_text(encoding="utf-8"))
    validate_manifest(data)
    assert copy.deepcopy(data) == valid_manifest()


def model_entry(**overrides: Any) -> dict[str, Any]:
    entry = {
        "role": "judge",
        "family": "mistral",
        "id": "mistralai/Mistral-Small-4-119B-2603",
        "provider": "api",
        "context_cap": 131072,
        "output_cap": 4096,
        "price": 0.0,
    }
    entry.update(overrides)
    return entry


def set_models(manifest: dict[str, Any], value: Any) -> dict[str, Any]:
    manifest["models"] = value
    return manifest


@pytest.mark.parametrize(
    ("mutate", "fragment"),
    [
        (lambda m: m.update(schema="H10.2"), "schema"),
        (lambda m: set_models(m, "x"), "models must be a list"),
        (lambda m: set_models(m, [1]), "not a JSON object"),
        (lambda m: set_models(m, [model_entry(zzz=1)]), "unknown fields"),
        (lambda m: set_models(m, [model_entry(role="")]), "missing role"),
        (lambda m: set_models(m, [model_entry(context_cap=0)]), "context_cap"),
        (lambda m: set_models(m, [model_entry(price="0")]), "price"),
        (lambda m: m["budget"].update(zzz=1), "budget: unknown fields"),
        (lambda m: m["budget"].pop("currency"), "currency"),
        (lambda m: m["budget"].update(ceiling=-1), "ceiling"),
        (lambda m: m["budget"].update(gpu_hours="x"), "gpu_hours"),
        (lambda m: m["budget"].update(memory_cap=-5), "memory_cap"),
        (lambda m: m["budget"].update(concurrency=0), "concurrency"),
        (lambda m: m.update(approval="x"), "approval must be a JSON object"),
        (lambda m: m["approval"].update(zzz=1), "approval: unknown fields"),
        (lambda m: m["approval"].update(owners=[]), "owners"),
        (lambda m: m["approval"].update(date=""), "date"),
        (lambda m: m["approval"].update(permitted="x"), "permitted"),
        (lambda m: m["approval"].pop("authorization"), "authorization"),
        (lambda m: m["approval"].update(protocol_digest="xx"), "protocol_digest"),
        (lambda m: m.update(analysis="x"), "analysis must be a JSON object"),
        (lambda m: m["analysis"].update(zzz=1), "analysis: unknown fields"),
        (lambda m: m["analysis"].update(languages=["de"]), "languages"),
        (lambda m: m["analysis"].update(tasks=[]), "tasks"),
        (lambda m: m["analysis"].update(boundaries=[3, 1]), "boundaries"),
        (lambda m: m["analysis"].update(eligibility=""), "eligibility"),
        (lambda m: m["analysis"].update(delta="x"), "delta"),
        (lambda m: m["analysis"].update(models=[]), "models"),
        (lambda m: m["analysis"].update(models=[1]), "invalid model entry"),
        (lambda m: m["analysis"].update(modes=[]), "modes"),
        (lambda m: m["analysis"].update(tie=""), "tie"),
        (lambda m: m["analysis"].update(resamples=0), "resamples"),
        (lambda m: m.update(artifacts="x"), "artifacts must be a list"),
        (lambda m: m.update(artifacts=[1]), "not a JSON object"),
        (
            lambda m: m.update(artifacts=[{"path": "a", "type": "tasks", "zzz": 1}]),
            "unknown fields",
        ),
        (lambda m: m.update(artifacts=[{"path": "a"}]), "missing type"),
        (lambda m: m.update(cutoff_utc=""), "cutoff_utc"),
        (lambda m: m.update(split_sha256="xx"), "split_sha256"),
        (lambda m: m.update(software="x"), "software must be"),
    ],
)
def test_manifest_problem_cases(
    mutate: Callable[[dict[str, Any]], None], fragment: str
) -> None:
    manifest = valid_manifest()
    mutate(manifest)
    problems = manifest_problems(manifest)
    assert any(fragment in p for p in problems), problems
    with pytest.raises(InvalidInputError):
        validate_manifest(manifest)
