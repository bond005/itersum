import importlib.util

import pytest

spec = importlib.util.spec_from_file_location("scores", "scripts/h9_public_scores.py")
assert spec and spec.loader
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_winner_credit():
    assert m.credit([1, 1, 0], [1, 0, 0]) is None
    assert m.credit([1, 0, 0], [1, 1, 0]) == 0.5
    assert m.credit([1, 0, 0], [0, 1, 0]) == 0
    assert m.credit([0, 1, 0], [0, 1, 0]) == 1


def test_native_and_windowed_limits():
    for name in ("mbert", "xlmr", "rosberta", "mnli"):
        assert m.limits(name) == (512,)
    assert m.limits("bge") == m.limits("gte") == (512, 8192)
    assert m.primary(("rosberta", 20, 512))
    assert not m.primary(("bge", 24, 512))
    assert m.primary(("bge", 24, 8192))


def test_select_on_development_only():
    import pandas as pd

    scores = pd.DataFrame({"a": [1, 2, 3], "b": [3, 2, 1], "c": [1, 1, 1]})
    assert m.select(scores, pd.Series([0, 1, 2])) == "a"
    with pytest.raises(ValueError):
        m.select(scores.iloc[:-1], pd.Series([0, 1, 2]))


def test_report_matched_groups(capsys):
    import pandas as pd

    rows = pd.DataFrame(
        [
            (doc, kind, kind / 2, split)
            for doc, split in [("a", "selection"), ("b", "holdout")]
            for kind in range(3)
        ],
        columns=m.KEY + ["q_mistral", "split"],
    )
    scores = pd.DataFrame(
        [
            (doc, kind, model, layer, limit, kind if layer == 2 else -kind)
            for doc in "ab"
            for kind in range(3)
            for model, count in [("gte", 12), ("bge", 24)]
            for layer in range(1, count + 1)
            for limit in [512, 8192]
        ],
        columns=m.KEY + m.PARAMS + ["f1"],
    )
    m._report("en_mtrag", rows, scores)
    assert capsys.readouterr().out.count("hits 1.0 1") == 2
    with pytest.raises(ValueError):
        m._report("en_mtrag", rows, scores.iloc[:-1])
