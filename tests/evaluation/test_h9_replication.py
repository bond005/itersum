import importlib.util

import pytest

spec = importlib.util.spec_from_file_location("replicate", "scripts/h9_replication.py")
assert spec and spec.loader
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_tail_after_prefix():
    text = "a" * 640 + ". " + "b" * 370 + "."
    prefix, tail = m.cut(text, len)
    assert len(prefix) >= 615 and tail == "b" * 370 + "."
    with pytest.raises(ValueError):
        m.cut("a" * 620, len)


def test_panel():
    assert m.panel([0, 9, 10], [4, 5, 10]) == (0.9, 0.5, 0.7)
    for bad in ([1, 2], [0, None, 7], [0, 10, 11], [1, True, 5]):
        with pytest.raises(ValueError):
            m.panel(bad, [1, 2, 3])


def test_splits_and_balanced_target():
    row = dict(
        doc_id="long-en00", cand_id="rewrite", split="holdout", reference="ref", candidate="test"
    )
    ratings = {
        (row["doc_id"], "rewrite", judge, i): score
        for judge, values in [("mistral", [9, 8, 10]), ("glm", [5, 2, 7])]
        for i, score in enumerate(values)
    }
    result = m.annotate(row, ratings, "selection")
    assert result["split"] == "selection"
    assert result["q_mistral"] == 0.9 and result["q_glm"] == 0.5
    assert result["quality"] == 0.7
    ratings.popitem()
    with pytest.raises(KeyError):
        m.annotate(row, ratings, "selection")


def test_blind_rating():
    row = dict(reference="gold", candidate="sample", cand_id="tail_swap", q_mistral=1)
    prompts = [m.prompt_for(row, i) for i in range(3)]
    assert len(set(prompts)) == 3
    assert all("tail_swap" not in p and "gold" in p and "sample" in p for p in prompts)
    assert m.parse('{"score":8}', "stop") == 8
    for text, reason in [("{}", "stop"), ('{"score":10}', "length"), ('{"score":11}', "stop")]:
        with pytest.raises(ValueError):
            m.parse(text, reason)
