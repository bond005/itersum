"""H10-D6a milestone 2: run --stage dispatch, resume and live gating."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from itersum.evaluation.h10.errors import IntegrityError, InvalidInputError
from itersum.evaluation.h10.providers import FakeProvider
from itersum.evaluation.h10.run import bin_budgets, run_stage


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_jsonl(tmp_path: Path, name: str, rows: list[dict[str, Any]]) -> Path:
    path = tmp_path / name
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def manifest(
    tmp_path: Path,
    artifacts: list[dict[str, str]],
    *,
    models: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if models is None:
        models = [
            {
                "role": "generator",
                "family": "qwen",
                "id": "Qwen/Qwen3-8B",
                "provider": "cascade",
                "context_cap": 131072,
                "output_cap": 8192,
                "price": 0.0,
            }
        ]
    return {
        "schema": "H10.1",
        "run_id": "pilot-test",
        "phase": "pilot",
        "seed": 42,
        "cutoff_utc": "2027-01-01T00:00:00Z",
        "git_commit": "0" * 40,
        "patch_sha256": "0" * 64,
        "lock_sha256": "0" * 64,
        "protocol_sha256": "0" * 64,
        "prompts_sha256": "0" * 64,
        "source_registry_sha256": "0" * 64,
        "split_sha256": None,
        "models": models,
        "software": {"python": "3.12"},
        "hardware": {"gpu": "none"},
        "budget": {
            "currency": "rub",
            "ceiling": 1000.0,
            "input_token_cap": 100000,
            "output_token_cap": 100000,
            "gpu_hours": 0,
            "reader_hours": 0,
            "memory_cap": None,
            "latency_cap": None,
            "concurrency": 1,
        },
        "approval": {
            "owners": ["lead"],
            "date": "2027-01-01",
            "permitted": ["generate"],
            "protocol_digest": "0" * 64,
            "authorization": "test",
        },
        "analysis": {
            "languages": ["en", "ru"],
            "tasks": ["grounded_qa"],
            "boundaries": [512, 1024, 2048, 4096, 8192],
            "eligibility": "both sides above 512 tokens",
            "delta": 0.02,
            "epsilon": 0.02,
            "models": ["gte:8:full", "mnli:19:window"],
            "modes": ["full", "window", "prefix"],
            "tie": "lower_p95_then_peak_then_lexicographic",
            "resamples": 10000,
            "reduced": False,
        },
        "artifacts": artifacts,
    }


def write_manifest(tmp_path: Path, data: dict[str, Any]) -> Path:
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path


REGISTER_ROW = {
    "locator": "unused",
    "dataset": "wiki",
    "revision": "r1",
    "language": "ru",
    "license": "CC BY-SA 4.0",
    "attribution": "Wikipedia",
    "use_ok": True,
    "send_ok": True,
    "redistribute_ok": True,
    "reviewer": "curator",
    "review_ref": "r1",
    "retrieved_utc": "2027-01-01T00:00:00Z",
    "qid": "Q1",
}


def test_sources_end_to_end(tmp_path: Path) -> None:
    locator = tmp_path / "doc.txt"
    locator.write_text("Текст документа.", encoding="utf-8")
    write_jsonl(tmp_path, "register.jsonl", [dict(REGISTER_ROW, locator=str(locator))])
    data = manifest(tmp_path, [{"path": "register.jsonl", "type": "register"}])
    path = write_manifest(tmp_path, data)
    code = run_stage(data, path, "sources")
    assert code == 0
    sources = read_jsonl(tmp_path / "sources.jsonl")
    assert len(sources) == 1
    assert sources[0]["clean_sha256"] == sha256("Текст документа.")


def test_split_end_to_end(tmp_path: Path) -> None:
    sources = [
        {
            "source_id": "s1",
            "dataset": "wiki",
            "revision": "r1",
            "locator": str(tmp_path / "s1.txt"),
            "retrieved_utc": "2027-01-01T00:00:00Z",
            "language": "ru",
            "license": "CC",
            "attribution": "a",
            "use_ok": True,
            "send_ok": True,
            "redistribute_ok": True,
            "reviewer": "r",
            "review_ref": "r1",
            "raw_sha256": "0" * 64,
            "clean_sha256": "0" * 64,
            "qid": "Q1",
        }
    ]
    (tmp_path / "s1.txt").write_text("alpha", encoding="utf-8")
    write_jsonl(tmp_path, "sources.jsonl", sources)
    data = manifest(tmp_path, [{"path": "sources.jsonl", "type": "sources"}])
    data["phase"] = "pilot"
    path = write_manifest(tmp_path, data)
    assert run_stage(data, path, "split") == 0
    splits = read_jsonl(tmp_path / "split.jsonl")
    assert splits[0]["split"] == "pilot"


def test_split_before_texts_exist(tmp_path: Path) -> None:
    """Диспетчер не должен передавать split ещё не созданный texts.jsonl.

    Первый прогон пилота: этап split идёт до курации задач, а манифест
    объявляет артефакт ``texts`` заранее (файл появится на generate).
    """
    sources = [
        {
            "source_id": "s1",
            "dataset": "wiki",
            "revision": "r1",
            "locator": str(tmp_path / "s1.txt"),
            "retrieved_utc": "2027-01-01T00:00:00Z",
            "language": "ru",
            "license": "CC",
            "attribution": "a",
            "use_ok": True,
            "send_ok": True,
            "redistribute_ok": True,
            "reviewer": "r",
            "review_ref": "r1",
            "raw_sha256": "0" * 64,
            "clean_sha256": "0" * 64,
            "qid": "Q1",
        }
    ]
    (tmp_path / "s1.txt").write_text("alpha", encoding="utf-8")
    write_jsonl(tmp_path, "sources.jsonl", sources)
    data = manifest(
        tmp_path,
        [
            {"path": "sources.jsonl", "type": "sources"},
            {"path": "texts.jsonl", "type": "texts"},
        ],
    )
    data["phase"] = "pilot"
    path = write_manifest(tmp_path, data)
    assert run_stage(data, path, "split") == 0
    splits = read_jsonl(tmp_path / "split.jsonl")
    assert splits[0]["split"] == "pilot"


def test_generate_with_factory(tmp_path: Path) -> None:
    tasks = [
        {
            "task_id": "t1",
            "track": "A",
            "task": "grounded_qa",
            "language": "en",
            "domain": "science",
            "topic_id": "top1",
            "group_id": "g1",
            "split": "development",
            "instruction": "Answer.",
            "evidence_ids": [],
            "reference_id": "r1",
            "target_bin": "1-512",
            "provenance": "expert",
            "reserved": False,
        }
    ]
    texts = [
        {
            "text_id": "r1",
            "source_ids": [],
            "language": "en",
            "role": "reference",
            "text": "Reference.",
            "sha256": sha256("Reference."),
            "sections": [],
            "lengths": {},
        }
    ]
    prompts = {"generator": {"en": "System", "ru": "System"}}
    write_jsonl(tmp_path, "tasks.jsonl", tasks)
    write_jsonl(tmp_path, "texts.jsonl", texts)
    (tmp_path / "prompts.json").write_text(
        json.dumps(prompts, ensure_ascii=False), encoding="utf-8"
    )
    data = manifest(
        tmp_path,
        [
            {"path": "tasks.jsonl", "type": "tasks"},
            {"path": "texts.jsonl", "type": "texts"},
            {"path": "prompts.json", "type": "prompts"},
        ],
    )
    path = write_manifest(tmp_path, data)

    def factory(entry: dict[str, Any]) -> FakeProvider:
        return FakeProvider(
            role=entry["role"], family=entry["family"], name=entry["id"], seed=42
        )

    assert (
        run_stage(
            data,
            path,
            "generate",
            resume=False,
            live=False,
            provider_factory=factory,
        )
        == 0
    )
    pairs = read_jsonl(tmp_path / "pairs.jsonl")
    assert len(pairs) == 1
    assert pairs[0]["status"] == "ok"


def test_unknown_stage_is_invalid_input(tmp_path: Path) -> None:
    data = manifest(tmp_path, [])
    path = write_manifest(tmp_path, data)
    with pytest.raises(InvalidInputError):
        run_stage(data, path, "bogus")


def test_live_unknown_provider_kind_rejected(tmp_path: Path) -> None:
    data = manifest(tmp_path, [])
    path = write_manifest(tmp_path, data)
    with pytest.raises(InvalidInputError):
        run_stage(data, path, "generate", resume=False, live=True)


def test_offline_generate_without_factory_is_invalid(tmp_path: Path) -> None:
    data = manifest(tmp_path, [])
    path = write_manifest(tmp_path, data)
    with pytest.raises(InvalidInputError):
        run_stage(data, path, "generate", resume=False, live=False)


def test_resume_state_rejects_changed_manifest(tmp_path: Path) -> None:
    locator = tmp_path / "doc.txt"
    locator.write_text("Текст документа.", encoding="utf-8")
    write_jsonl(tmp_path, "register.jsonl", [dict(REGISTER_ROW, locator=str(locator))])
    data = manifest(tmp_path, [{"path": "register.jsonl", "type": "register"}])
    path = write_manifest(tmp_path, data)
    assert run_stage(data, path, "sources") == 0
    assert run_stage(data, path, "sources", resume=True) == 0
    data["cutoff_utc"] = "2027-01-02T00:00:00Z"
    path = write_manifest(tmp_path, data)
    with pytest.raises(IntegrityError):
        run_stage(data, path, "sources", resume=True)


def test_bin_budgets_fixed_d6a_values() -> None:
    budgets = bin_budgets({"boundaries": [512, 1024, 2048, 4096, 8192]})
    assert budgets == {
        "1-512": 1024,
        "513-1024": 2048,
        "1025-2048": 4096,
        "2049-4096": 8192,
        "4097-8192": 12288,
    }


def test_cli_run_sources_offline(tmp_path: Path) -> None:
    locator = tmp_path / "doc.txt"
    locator.write_text("Текст документа.", encoding="utf-8")
    write_jsonl(tmp_path, "register.jsonl", [dict(REGISTER_ROW, locator=str(locator))])
    data = manifest(tmp_path, [{"path": "register.jsonl", "type": "register"}])
    path = write_manifest(tmp_path, data)
    script = Path(__file__).resolve().parents[3] / "scripts" / "h10.py"
    result = subprocess.run(
        [sys.executable, str(script), "run", "--manifest", str(path), "--stage", "sources"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0
    assert (tmp_path / "sources.jsonl").exists()


def test_cli_run_live_unknown_kind_exits_two(tmp_path: Path) -> None:
    data = manifest(tmp_path, [])
    path = write_manifest(tmp_path, data)
    script = Path(__file__).resolve().parents[3] / "scripts" / "h10.py"
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "run",
            "--manifest",
            str(path),
            "--stage",
            "generate",
            "--live",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 2


def test_cli_run_unknown_stage_exits_two(tmp_path: Path) -> None:
    data = manifest(tmp_path, [])
    path = write_manifest(tmp_path, data)
    script = Path(__file__).resolve().parents[3] / "scripts" / "h10.py"
    result = subprocess.run(
        [sys.executable, str(script), "run", "--manifest", str(path), "--stage", "bogus"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 2


def _model(role: str, family: str, model_id: str) -> dict[str, Any]:
    return {
        "role": role,
        "family": family,
        "id": model_id,
        "provider": "cascade",
        "context_cap": 131072,
        "output_cap": 8192,
        "price": 0.0,
    }


class _EchoTranslator(FakeProvider):
    def __call__(
        self,
        attempt: int,
        fingerprint: Any,
        *,
        system: str | None = None,
        user: str = "",
    ) -> Any:
        from itersum.evaluation.h10.providers import ProviderResult, Usage

        super().__call__(attempt, fingerprint, system=system, user=user)
        try:
            payload = json.loads(user)
        except Exception:
            return ProviderResult(False, "malformed", None, None)
        items = payload if isinstance(payload, list) else payload["items"]
        out = [{"id": item["id"], "text": "TR " + item["text"]} for item in items]
        return ProviderResult(
            True, "stop", json.dumps(out, ensure_ascii=False), Usage(1, 1)
        )


class _Judge(FakeProvider):
    def __call__(
        self,
        attempt: int,
        fingerprint: Any,
        *,
        system: str | None = None,
        user: str = "",
    ) -> Any:
        from itersum.evaluation.h10.providers import ProviderResult, Usage

        super().__call__(attempt, fingerprint, system=system, user=user)
        payload = json.loads(user.rsplit("\n", 1)[-1])
        if "anchor" in payload:
            verdict: dict[str, Any] = {"reason": "ok", "choice": "left"}
        else:
            verdict = {"reason": "ok", "score": 7}
            if self.spec.family == "mistral":
                verdict["coverage"] = 6
                verdict["support"] = 8
        return ProviderResult(
            True, "stop", json.dumps(verdict, ensure_ascii=False), Usage(1, 1)
        )


def test_translate_end_to_end(tmp_path: Path) -> None:
    edition = "Заголовок.\nПервый абзац."
    texts = [
        {
            "text_id": "ru_ed",
            "source_ids": ["s_ru"],
            "language": "ru",
            "role": "source",
            "text": edition,
            "sha256": sha256(edition),
            "sections": [],
            "lengths": {},
        },
        {
            "text_id": "en_ref",
            "source_ids": ["s_en"],
            "language": "en",
            "role": "reference",
            "text": "English original.",
            "sha256": sha256("English original."),
            "sections": [],
            "lengths": {},
        },
    ]
    tasks = [
        {
            "task_id": "b1",
            "track": "B",
            "task": "edition",
            "language": "en",
            "domain": "history",
            "topic_id": "top1",
            "group_id": "g1",
            "split": "development",
            "instruction": "Compare editions.",
            "evidence_ids": [],
            "reference_id": "en_ref",
            "target_bin": "1-512",
            "provenance": "editorial",
            "reserved": False,
        }
    ]
    split = [
        {
            "group_id": "g1",
            "split": "development",
            "reserved": False,
            "source_ids": ["s_ru", "s_en"],
        }
    ]
    sources = [
        {
            "source_id": "s_ru",
            "dataset": "wiki",
            "revision": "r1",
            "locator": "unused",
            "retrieved_utc": "2027-01-01T00:00:00Z",
            "language": "ru",
            "license": "CC",
            "attribution": "a",
            "use_ok": True,
            "send_ok": True,
            "redistribute_ok": True,
            "reviewer": "r",
            "review_ref": "r1",
            "raw_sha256": "0" * 64,
            "clean_sha256": "0" * 64,
            "qid": "Q1",
        },
        {
            "source_id": "s_en",
            "dataset": "wiki",
            "revision": "r1",
            "locator": "unused",
            "retrieved_utc": "2027-01-01T00:00:00Z",
            "language": "en",
            "license": "CC",
            "attribution": "a",
            "use_ok": True,
            "send_ok": True,
            "redistribute_ok": True,
            "reviewer": "r",
            "review_ref": "r1",
            "raw_sha256": "0" * 64,
            "clean_sha256": "0" * 64,
            "qid": "Q1",
        },
    ]
    write_jsonl(tmp_path, "texts.jsonl", texts)
    write_jsonl(tmp_path, "tasks.jsonl", tasks)
    write_jsonl(tmp_path, "split.jsonl", split)
    write_jsonl(tmp_path, "sources.jsonl", sources)
    (tmp_path / "prompts.json").write_text(
        json.dumps(
            {"translator": {"en": "SYS-EN", "ru": "SYS-RU"}}, ensure_ascii=False
        ),
        encoding="utf-8",
    )
    data = manifest(
        tmp_path,
        [
            {"path": "tasks.jsonl", "type": "tasks"},
            {"path": "texts.jsonl", "type": "texts"},
            {"path": "split.jsonl", "type": "split"},
            {"path": "sources.jsonl", "type": "sources"},
            {"path": "prompts.json", "type": "prompts"},
        ],
        models=[
            _model("translator", "inkling", "inkling-2-mini"),
            _model("translator", "qwen", "qwen3.8-27b"),
        ],
    )
    path = write_manifest(tmp_path, data)

    def factory(entry: dict[str, Any]) -> Any:
        return _EchoTranslator(
            role="translator", family=entry["family"], name=entry["id"], seed=42
        )

    assert run_stage(data, path, "translate", provider_factory=factory) == 0
    pairs = read_jsonl(tmp_path / "pairs.jsonl")
    assert len(pairs) == 1
    assert pairs[0]["status"] == "ok"


def test_compare_end_to_end(tmp_path: Path) -> None:
    anchor_text = "Якорная статья с достаточной длиной текста."
    linked_text = "Статья напрямую связанная с якорем."
    class_text = "Статья того же класса без прямой связи."
    far_text = "Статья из другого домена о другом."
    texts = [
        {
            "text_id": "anchor",
            "source_ids": ["s_anchor"],
            "language": "ru",
            "role": "anchor",
            "text": anchor_text,
            "sha256": sha256(anchor_text),
            "sections": [],
            "lengths": {},
        },
        {
            "text_id": "linked",
            "source_ids": ["s_linked"],
            "language": "ru",
            "role": "source",
            "text": linked_text,
            "sha256": sha256(linked_text),
            "sections": [],
            "lengths": {},
        },
        {
            "text_id": "class",
            "source_ids": ["s_class"],
            "language": "ru",
            "role": "source",
            "text": class_text,
            "sha256": sha256(class_text),
            "sections": [],
            "lengths": {},
        },
        {
            "text_id": "far",
            "source_ids": ["s_far"],
            "language": "ru",
            "role": "source",
            "text": far_text,
            "sha256": sha256(far_text),
            "sections": [],
            "lengths": {},
        },
    ]
    tasks = [
        {
            "task_id": "c1",
            "track": "C",
            "task": "relatedness",
            "language": "ru",
            "domain": "history",
            "topic_id": "top1",
            "group_id": "g1",
            "split": "development",
            "instruction": "Which is closer?",
            "evidence_ids": [],
            "reference_id": "anchor",
            "target_bin": "1-512",
            "provenance": "editorial",
            "reserved": False,
        }
    ]

    def source_row(source_id: str, qid: str, domain: str, topic: str) -> dict[str, Any]:
        return {
            "source_id": source_id,
            "dataset": "wiki",
            "revision": "r1",
            "locator": "unused",
            "retrieved_utc": "2027-01-01T00:00:00Z",
            "language": "ru",
            "license": "CC",
            "attribution": "a",
            "use_ok": True,
            "send_ok": True,
            "redistribute_ok": True,
            "reviewer": "r",
            "review_ref": "r1",
            "raw_sha256": "0" * 64,
            "clean_sha256": "0" * 64,
            "qid": qid,
            "domain": domain,
            "topic_id": topic,
        }

    sources = [
        source_row("s_anchor", "Q1", "history", "top1"),
        source_row("s_linked", "Q2", "history", "top2"),
        source_row("s_class", "Q3", "history", "top1"),
        source_row("s_far", "Q4", "biology", "top3"),
    ]
    write_jsonl(tmp_path, "texts.jsonl", texts)
    write_jsonl(tmp_path, "tasks.jsonl", tasks)
    write_jsonl(tmp_path, "sources.jsonl", sources)
    write_jsonl(tmp_path, "links.jsonl", [{"qid": "Q1", "linked_qids": ["Q2"]}])
    data = manifest(
        tmp_path,
        [
            {"path": "tasks.jsonl", "type": "tasks"},
            {"path": "texts.jsonl", "type": "texts"},
            {"path": "sources.jsonl", "type": "sources"},
            {"path": "links.jsonl", "type": "links"},
        ],
    )
    path = write_manifest(tmp_path, data)
    assert run_stage(data, path, "compare") == 0
    assert len(read_jsonl(tmp_path / "comparisons.jsonl")) == 3


def test_review_end_to_end(tmp_path: Path) -> None:
    texts = [
        {
            "text_id": "ref1",
            "source_ids": [],
            "language": "en",
            "role": "reference",
            "text": "Reference answer.",
            "sha256": sha256("Reference answer."),
            "sections": [],
            "lengths": {},
        },
        {
            "text_id": "cand1",
            "source_ids": [],
            "language": "en",
            "role": "candidate",
            "text": "Candidate answer.",
            "sha256": sha256("Candidate answer."),
            "sections": [],
            "lengths": {},
        },
    ]
    pairs = [
        {
            "pair_id": "p1",
            "task_id": "t1",
            "candidate_id": "cand1",
            "origin": "qwen",
            "variant": "core",
            "bin_ref": "1-512",
            "bin_cand": "1-512",
            "status": "ok",
        }
    ]
    tasks = [
        {
            "task_id": "t1",
            "track": "A",
            "task": "grounded_qa",
            "language": "en",
            "domain": "science",
            "topic_id": "top1",
            "group_id": "g1",
            "split": "development",
            "instruction": "Answer.",
            "evidence_ids": [],
            "reference_id": "ref1",
            "target_bin": "1-512",
            "provenance": "expert",
            "reserved": False,
        }
    ]
    write_jsonl(tmp_path, "texts.jsonl", texts)
    write_jsonl(tmp_path, "pairs.jsonl", pairs)
    write_jsonl(tmp_path, "comparisons.jsonl", [])
    write_jsonl(tmp_path, "tasks.jsonl", tasks)
    (tmp_path / "prompts.json").write_text(
        json.dumps(
            {
                "review": {"en": "REV", "ru": "REV"},
                "ab": {"en": "AB", "ru": "AB"},
                "c": {"en": "C", "ru": "C"},
                "views": ["V0", "V1", "V2"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    data = manifest(
        tmp_path,
        [
            {"path": "pairs.jsonl", "type": "pairs"},
            {"path": "comparisons.jsonl", "type": "comparisons"},
            {"path": "texts.jsonl", "type": "texts"},
            {"path": "tasks.jsonl", "type": "tasks"},
            {"path": "prompts.json", "type": "prompts"},
        ],
        models=[
            _model("judge", "mistral", "Mistral-Small-4-119B-2603"),
            _model("judge", "glm", "glm-5.3-flash"),
        ],
    )
    path = write_manifest(tmp_path, data)

    def factory(entry: dict[str, Any]) -> Any:
        return _Judge(role="judge", family=entry["family"], name=entry["id"], seed=42)

    assert run_stage(data, path, "review", provider_factory=factory) == 0
    assert len(read_jsonl(tmp_path / "reviews.jsonl")) == 6


def test_aggregate_end_to_end(tmp_path: Path) -> None:
    reviews = [
        {
            "review_id": f"r-{view}",
            "item_id": "p1",
            "reviewer_id": "mistral",
            "kind": "model",
            "view": view,
            "order": "RC",
            "status": "ok",
            "score": 8,
            "reason": "ok",
        }
        for view in range(3)
    ]
    reviews += [
        {
            "review_id": f"g-{view}",
            "item_id": "p1",
            "reviewer_id": "glm",
            "kind": "model",
            "view": view,
            "order": "RC",
            "status": "ok",
            "score": 6,
            "reason": "ok",
        }
        for view in range(3)
    ]
    pairs = [
        {
            "pair_id": "p1",
            "task_id": "t1",
            "candidate_id": "cand1",
            "origin": "qwen",
            "variant": "core",
            "bin_ref": "1-512",
            "bin_cand": "1-512",
            "status": "ok",
        }
    ]
    write_jsonl(tmp_path, "reviews.jsonl", reviews)
    write_jsonl(tmp_path, "pairs.jsonl", pairs)
    write_jsonl(tmp_path, "comparisons.jsonl", [])
    data = manifest(
        tmp_path,
        [
            {"path": "reviews.jsonl", "type": "reviews"},
            {"path": "pairs.jsonl", "type": "pairs"},
            {"path": "comparisons.jsonl", "type": "comparisons"},
        ],
    )
    path = write_manifest(tmp_path, data)
    assert run_stage(data, path, "aggregate") == 0
    labels = read_jsonl(tmp_path / "labels.jsonl")
    assert labels[0]["quality"] == 0.7


def test_check_state_detects_both_hash_orderings(tmp_path: Path) -> None:
    from itersum.evaluation.h10.run import _check_state

    (tmp_path / "state.json").write_text(
        json.dumps({"sources": "a" * 64}), encoding="utf-8"
    )
    with pytest.raises(IntegrityError):
        _check_state(tmp_path, "sources", "b" * 64, True)
    with pytest.raises(IntegrityError):
        _check_state(tmp_path, "sources", "9" * 64, True)
    _check_state(tmp_path, "sources", "a" * 64, True)


# -- веха 3: этап score, фабрика адаптеров и подсчёты D5a -------------------


def score_tables(tmp_path: Path) -> dict[str, Any]:
    tasks = [
        {
            "task_id": "t1",
            "track": "A",
            "task": "grounded_qa",
            "language": "en",
            "domain": "science",
            "topic_id": "top1",
            "group_id": "g1",
            "split": "development",
            "instruction": "Q1",
            "evidence_ids": [],
            "reference_id": "r1",
            "target_bin": "long",
            "provenance": "expert",
            "reserved": False,
        }
    ]
    pairs = [
        {
            "pair_id": "p1",
            "task_id": "t1",
            "candidate_id": "c1",
            "origin": "qwen",
            "variant": "core",
            "bin_ref": "long",
            "bin_cand": "long",
            "status": "ok",
        }
    ]
    texts = [
        {
            "text_id": "c1",
            "source_ids": [],
            "language": "en",
            "role": "candidate",
            "text": "candidate one two",
            "sha256": "a" * 64,
            "sections": [],
            "lengths": {},
        },
        {
            "text_id": "r1",
            "source_ids": [],
            "language": "en",
            "role": "reference",
            "text": "reference one two",
            "sha256": "b" * 64,
            "sections": [],
            "lengths": {},
        },
    ]
    write_jsonl(tmp_path, "tasks.jsonl", tasks)
    write_jsonl(tmp_path, "pairs.jsonl", pairs)
    write_jsonl(tmp_path, "texts.jsonl", texts)
    data = manifest(
        tmp_path,
        [
            {"path": "tasks.jsonl", "type": "tasks"},
            {"path": "pairs.jsonl", "type": "pairs"},
            {"path": "texts.jsonl", "type": "texts"},
        ],
    )
    data["analysis"]["models"] = ["gte:4:full", "mbert:9:window"]
    path = write_manifest(tmp_path, data)
    return {"data": data, "path": path}


def test_score_end_to_end(tmp_path: Path) -> None:
    bundle = score_tables(tmp_path)
    assert run_stage(bundle["data"], bundle["path"], "score") == 0
    assert (tmp_path / "scores.parquet").exists()
    from itersum.evaluation.h10.tables import SCORE_FIELDS, SCORE_OPTIONAL, read_table

    rows = read_table(tmp_path / "scores.parquet", SCORE_FIELDS, SCORE_OPTIONAL)
    assert {row["status"] for row in rows} == {"ok"}
    assert len(rows) == 2


def test_score_injects_adapter_factory(tmp_path: Path) -> None:
    from itersum.evaluation.h10.encoders import FakeAdapterFactory

    bundle = score_tables(tmp_path)
    assert (
        run_stage(
            bundle["data"],
            bundle["path"],
            "score",
            adapter_factory=FakeAdapterFactory(seed=7),
        )
        == 0
    )


def test_score_live_switches_to_real_factory(tmp_path: Path) -> None:
    from itersum.evaluation.h10.encoders import FakeAdapterFactory
    from itersum.evaluation.h10.run import _score_factory

    offline = _score_factory(False, None)
    assert isinstance(offline, FakeAdapterFactory)
    custom = object()
    assert _score_factory(False, custom) is custom
    live = _score_factory(True, None)
    assert not isinstance(live, FakeAdapterFactory)
    assert callable(getattr(live, "handle", None))


def test_score_stage_known(tmp_path: Path) -> None:
    from itersum.evaluation.h10.run import STAGE_NAMES

    assert "score" in STAGE_NAMES
    bundle = score_tables(tmp_path)
    with pytest.raises(InvalidInputError):
        run_stage(bundle["data"], bundle["path"], "bogus")


def test_tokenizer_for_counts_with_fake_loader() -> None:
    from itersum.evaluation.h10.run import tokenizer_for

    class FakeLoaderTokenizer:
        def build_inputs_with_special_tokens(self, ids):
            return [0, *list(ids), 1]

        def encode(self, text, add_special_tokens=False):
            if add_special_tokens:
                return [0, *[1] * len(text.split()), 1]
            return [1] * len(text.split())

    def loader(_key: str):
        return FakeLoaderTokenizer()

    count = tokenizer_for("gte", loader=loader)
    assert count("a b c") == 5  # 3 содержательных + CLS + SEP


def test_cli_run_score_offline(tmp_path: Path) -> None:
    bundle = score_tables(tmp_path)
    repo = Path(__file__).resolve().parents[3]
    result = subprocess.run(
        [sys.executable, str(repo / "scripts" / "h10.py"), "run",
         "--manifest", str(bundle["path"]), "--stage", "score", "--offline"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "scores.parquet").exists()


def _final_scene(tmp_path: Path) -> dict[str, Any]:
    """Мини-сцена для validate: 2 группы validation, согласованные читатели."""
    rows = {
        "split.jsonl": [
            {"group_id": "g1", "split": "validation", "reserved": False, "source_ids": []},
            {"group_id": "g2", "split": "validation", "reserved": False, "source_ids": []},
        ],
        "tasks.jsonl": [
            {
                "task_id": "t1",
                "track": "A",
                "task": "grounded_qa",
                "language": "en",
                "domain": "tech",
                "topic_id": "top1",
                "group_id": "g1",
                "split": "validation",
                "instruction": "Q",
                "evidence_ids": [],
                "reference_id": "ref1",
                "target_bin": "long",
                "provenance": "expert",
                "reserved": False,
            },
            {
                "task_id": "t2",
                "track": "A",
                "task": "grounded_qa",
                "language": "en",
                "domain": "tech",
                "topic_id": "top1",
                "group_id": "g2",
                "split": "validation",
                "instruction": "Q",
                "evidence_ids": [],
                "reference_id": "ref2",
                "target_bin": "long",
                "provenance": "expert",
                "reserved": False,
            },
        ],
        "pairs.jsonl": [
            {
                "pair_id": "p1",
                "task_id": "t1",
                "candidate_id": "c1",
                "origin": "qwen",
                "variant": "core",
                "bin_ref": "long",
                "bin_cand": "long",
                "status": "ok",
            },
            {
                "pair_id": "p2",
                "task_id": "t2",
                "candidate_id": "c2",
                "origin": "qwen",
                "variant": "core",
                "bin_ref": "long",
                "bin_cand": "long",
                "status": "ok",
            },
        ],
        "labels.jsonl": [
            {"item_id": "p1", "quality": 0.6, "human": 0.5, "n_valid": 6, "status": "ok"},
            {"item_id": "p2", "quality": 0.7, "human": 0.6, "n_valid": 6, "status": "ok"},
        ],
        "reviews.jsonl": [
            {
                "review_id": "r1a",
                "item_id": "p1",
                "reviewer_id": "reader1",
                "kind": "human",
                "view": 0,
                "order": "RC",
                "score": 4,
                "status": "ok",
            },
            {
                "review_id": "r1b",
                "item_id": "p1",
                "reviewer_id": "reader2",
                "kind": "human",
                "view": 0,
                "order": "RC",
                "score": 4,
                "status": "ok",
            },
            {
                "review_id": "r2a",
                "item_id": "p2",
                "reviewer_id": "reader1",
                "kind": "human",
                "view": 0,
                "order": "RC",
                "score": 5,
                "status": "ok",
            },
            {
                "review_id": "r2b",
                "item_id": "p2",
                "reviewer_id": "reader2",
                "kind": "human",
                "view": 0,
                "order": "RC",
                "score": 5,
                "status": "ok",
            },
        ],
        "agreement.json": [
            {"item_id": "p1", "n_valid": 2, "status": "ok"},
            {"item_id": "p2", "n_valid": 2, "status": "ok"},
        ],
        "comparisons.jsonl": [],
        "selection.json": [
            {
                "schema": "H10.1",
                "track": "A",
                "language": "en",
                "task": "grounded_qa",
                "bin": "long",
                "panel": "development",
                "target": "quality",
                "modern": "gte:8:full",
                "legacy": "mbert:9:window",
                "overall": "gte:8:full",
                "r": {},
                "undefined": [],
                "fixed": {},
                "panels": {},
                "leave_one_out": {},
                "n_pairs": 4,
                "n_groups": 2,
                "exclusions": 0,
                "input_sha256": "0" * 64,
            }
        ],
    }
    for name, table_rows in rows.items():
        write_jsonl(tmp_path, name, table_rows)
    artifacts = [
        {"path": name, "type": name.split(".")[0]}
        for name in (
            "selection.json",
            "labels.jsonl",
            "pairs.jsonl",
            "split.jsonl",
            "tasks.jsonl",
            "reviews.jsonl",
            "agreement.json",
            "comparisons.jsonl",
        )
    ]
    data = manifest(tmp_path, artifacts)
    path = write_manifest(tmp_path, data)
    return {"manifest": data, "path": path}


def test_run_stage_validate_end_to_end(tmp_path: Path) -> None:
    scene = _final_scene(tmp_path)
    code = run_stage(scene["manifest"], scene["path"], "validate")
    assert code == 0
    payload = json.loads((tmp_path / "validation.json").read_text(encoding="utf-8"))
    assert payload["pass"] is True


def test_run_stage_validate_rejects_live(tmp_path: Path) -> None:
    scene = _final_scene(tmp_path)
    with pytest.raises(InvalidInputError):
        run_stage(scene["manifest"], scene["path"], "validate", live=True)


def test_run_stage_validate_needs_selection_artifact(tmp_path: Path) -> None:
    data = manifest(tmp_path, [{"path": "labels.jsonl", "type": "labels"}])
    path = write_manifest(tmp_path, data)
    with pytest.raises(InvalidInputError, match="selection"):
        run_stage(data, path, "validate")


def test_run_stage_test_needs_freeze(tmp_path: Path) -> None:
    scene = _final_scene(tmp_path)
    from itersum.evaluation.h10.errors import IntegrityError

    with pytest.raises(IntegrityError, match="freeze"):
        run_stage(scene["manifest"], scene["path"], "test")


def test_run_stage_export_rejects_live(tmp_path: Path) -> None:
    scene = _final_scene(tmp_path)
    with pytest.raises(InvalidInputError, match="no live operations"):
        run_stage(scene["manifest"], scene["path"], "export", live=True)


def test_run_stage_verify_missing_release_is_integrity(tmp_path: Path) -> None:
    scene = _final_scene(tmp_path)
    with pytest.raises(IntegrityError, match="release"):
        run_stage(scene["manifest"], scene["path"], "verify")


def test_run_stage_trial_requires_live(tmp_path: Path) -> None:
    scene = _final_scene(tmp_path)
    with pytest.raises(InvalidInputError, match="live"):
        run_stage(scene["manifest"], scene["path"], "trial")
