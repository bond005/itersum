import importlib.util

import pytest

spec = importlib.util.spec_from_file_location("mtrag", "scripts/h9_mtrag.py")
assert spec and spec.loader
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_generation_is_blind():
    task = dict(history=["user: why?"], passages=["evidence"], reference="hidden-answer")
    prompt = m.generation_prompt(task, "en")
    assert "why?" in prompt and "evidence" in prompt and "hidden-answer" not in prompt
    task["passages"] = []
    assert "why?" in m.generation_prompt(task, "ru")


def test_aligned_sources():
    task = dict(input=[{}], contexts=[dict(document_id="id")], task_id="a")
    ru = dict(input=[{}], context=dict(documents=[dict(id="id")]), target="текст")
    assert m.align([task], ru) == task
    with pytest.raises(ValueError):
        m.align([], ru)
    with pytest.raises(ValueError):
        m.align([task, task], ru)


def test_merge_requires_matched_tasks(tmp_path):
    import json

    row = dict(
        lang="ru",
        split="selection",
        doc_id="1",
        reference="r",
        candidate="a",
        cand_id="qwen3-8b",
        q_mistral=0.9,
    )
    files = []
    for name in ("qwen3-8b", "meno-lite-0.1-IQ3_M", "gemma-4-E4B-it-Q3_K_M"):
        path = tmp_path / name
        path.write_text(json.dumps({**row, "cand_id": name}) + "\n")
        files.append(path)
    assert len(m.merge(files)) == 3
    files[1].write_text("")
    with pytest.raises(ValueError, match="matched"):
        m.merge(files)


def test_judge_blind(monkeypatch, tmp_path):
    def complete(prompt, *_):
        assert "hidden-generator" not in prompt and "hidden-type" not in prompt
        assert "gold text" in prompt and "prediction" in prompt
        return '{"score": 7}'

    monkeypatch.setattr(m, "complete", complete)
    task = dict(reference="gold text", answerability="hidden-type", history=[], passages=[])
    result = m.rate_candidate(task, "prediction", tmp_path, "hidden-generator")
    assert result["q_mistral"] == 0.7
    assert "history" not in result and "passages" not in result
