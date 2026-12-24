"""E3 tests: windowed BERTScore — windows, weights, alignment, hand-checkable sums."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from itersum.evaluation import metrics
from itersum.evaluation.windows import (
    _aligned_pairs,
    _windows_and_weights,
    windowed_bertscore,
)
from itersum.exceptions import InvalidConfigError


def word_tokenize(text: str) -> list[str]:
    """Fake tokenizer: one token per word; words double as token ids."""
    return text.split()


def word_decode(ids: list[str]) -> str:
    return " ".join(ids)


def jaccard_f1(candidate: str, reference: str) -> float:
    cand_words = set(candidate.split())
    ref_words = set(reference.split())
    return len(cand_words & ref_words) / len(cand_words | ref_words)


def make_jaccard_scorer() -> tuple[object, list[str]]:
    """A scorer whose F1 per pair is the Jaccard of the two texts' word sets."""
    calls: list[str] = []

    class JaccardScorer:
        def score(
            self, cands: list[str], refs: list[str], **kwargs: object
        ) -> tuple[object, object, list[float]]:
            assert kwargs.get("verbose") is False
            for candidate, reference in zip(cands, refs, strict=False):
                calls.extend([candidate, reference])
            return None, None, [jaccard_f1(c, r) for c, r in zip(cands, refs, strict=False)]

    return JaccardScorer(), calls


def windowed(candidate: str, reference: str, scorer: object) -> float:
    return windowed_bertscore(
        candidate, reference, scorer, tokenize=word_tokenize, decode=word_decode
    )


# -- window boundaries and novel weights (E3 examples 1-3) --


def test_single_window_short_pair() -> None:
    scorer, calls = make_jaccard_scorer()
    candidate = " ".join(f"c{i}" for i in range(1, 511))  # 510 tokens
    reference = "c1 c2"
    result = windowed(candidate, reference, scorer)
    assert result == pytest.approx(2 / 510)  # plain Jaccard, one scorer call
    assert len(calls) == 2  # one batch of one pair


def test_511_token_tail_coverage() -> None:
    scorer, calls = make_jaccard_scorer()
    candidate = " ".join(f"c{i}" for i in range(1, 512))  # 511 tokens
    reference = "c1"  # shared with the first candidate window only
    windows, novels = _windows_and_weights(word_tokenize(candidate), 510, 460)
    assert len(windows) == 2
    assert windows[0] == [f"c{i}" for i in range(1, 511)]
    assert windows[1] == [f"c{i}" for i in range(461, 512)]  # the tail token participates
    assert novels == [510, 1]
    result = windowed(candidate, reference, scorer)
    # pairs (0,0) and (1,0); J0 = 1/510, J1 = 0 -> final = (510/511)·(1/510) = 1/511
    assert result == pytest.approx(1 / 511)
    assert len(calls) == 4  # two window pairs in one batch


def test_1200_token_hand_calculation() -> None:
    scorer, _ = make_jaccard_scorer()
    # candidate: c1..c1200; reference: 40 words overlapping the windows at
    # c1..c20, c461..c470, c921..c930.
    candidate = " ".join(f"c{i}" for i in range(1, 1201))
    reference = " ".join(
        [f"c{i}" for i in list(range(1, 21)) + list(range(461, 471)) + list(range(921, 931))]
    )
    windows, novels = _windows_and_weights(word_tokenize(candidate), 510, 460)
    assert len(windows) == 3
    assert novels == [510, 460, 230]
    assert sum(novels) == 1200

    def window_text(ids: list[str]) -> str:
        return " ".join(ids)

    j0 = jaccard_f1(window_text(windows[0]), reference)
    j1 = jaccard_f1(window_text(windows[1]), reference)
    j2 = jaccard_f1(window_text(windows[2]), reference)
    # hand calculation: |ref| = 40 words; W0 inter 30/union 520, W1 inter
    # 20/union 530, W2 inter 10/union 310 -> final length-weighted F1.
    expected = (510 * (30 / 520) + 460 * (20 / 530) + 230 * (10 / 310)) / 1200
    assert j0 == pytest.approx(30 / 520)
    assert j1 == pytest.approx(20 / 530)
    assert j2 == pytest.approx(10 / 310)
    assert windowed(candidate, reference, scorer) == pytest.approx(expected)


# -- alignment (E3 examples 4-5) --


def test_equal_counts_diagonal_alignment() -> None:
    scorer, calls = make_jaccard_scorer()
    candidate = " ".join(f"c{i}" for i in range(1, 601))  # 600 tokens
    reference = " ".join(f"c{i}" for i in range(1, 541))  # 540 tokens
    result = windowed(candidate, reference, scorer)
    # two windows each; only the diagonal pairs (0,0) and (1,1) are scored
    window_pairs = list(zip(calls[0::2], calls[1::2], strict=False))
    assert len(window_pairs) == 2
    _, ref_side = window_pairs[0]
    assert word_tokenize(ref_side)[0] == "c1"  # window 0 of the reference
    _, ref_side = window_pairs[1]
    assert word_tokenize(ref_side)[0] == "c461"  # window 1 of the reference
    c_windows, c_novels = _windows_and_weights(word_tokenize(candidate), 510, 460)
    r_windows, r_novels = _windows_and_weights(word_tokenize(reference), 510, 460)
    assert c_novels == [510, 90]
    assert r_novels == [510, 30]
    j00 = jaccard_f1(word_decode(c_windows[0]), word_decode(r_windows[0]))
    j11 = jaccard_f1(word_decode(c_windows[1]), word_decode(r_windows[1]))
    w00 = (c_novels[0] / 600) * (r_novels[0] / 540)
    w11 = (c_novels[1] / 600) * (r_novels[1] / 540)
    expected = (w00 * j00 + w11 * j11) / (w00 + w11)
    assert result == pytest.approx(expected)


def test_interval_alignment_three_by_two() -> None:
    assert _aligned_pairs(3, 2) == [(0, 0), (1, 0), (1, 1), (2, 1)]
    assert _aligned_pairs(2, 3) == [(0, 0), (0, 1), (1, 1), (1, 2)]
    assert _aligned_pairs(2, 2) == [(0, 0), (1, 1)]


# -- degenerate and guard cases (E3 examples 6-7) --


def test_empty_side_scores_zero() -> None:
    scorer, calls = make_jaccard_scorer()
    assert windowed("", "x", scorer) == 0.0
    assert windowed("x", "", scorer) == 0.0
    assert calls == []


def test_missing_tokenizer_raises() -> None:
    with pytest.raises(InvalidConfigError, match="tokenizer"):
        windowed_bertscore("a", "b", SimpleNamespace())  # no _tokenizer attribute


def test_tokenizer_derived_from_scorer() -> None:
    scorer, calls = make_jaccard_scorer()
    scorer._tokenizer = SimpleNamespace(  # type: ignore[attr-defined]
        encode=lambda text, **kw: word_tokenize(text),
        decode=word_decode,
    )
    candidate = " ".join(f"c{i}" for i in range(1, 512))
    result = windowed_bertscore(candidate, "c1", scorer)
    assert result == pytest.approx(1 / 511)
    assert len(calls) == 4  # two window pairs through the derived tokenizer


def test_degenerate_helpers() -> None:
    assert _windows_and_weights([], 510, 460) == ([], [])
    from itersum.evaluation.windows import _aggregate

    assert _aggregate([], [], [], []) == 0.0


def test_safe_token_ids_clamps_model_max_length() -> None:
    from itersum.evaluation.windows import safe_token_count, safe_token_ids

    class HugeLimitTokenizer:
        model_max_length = 1e30
        encoded: list[dict[str, object]] = []

        def encode(self, text: str, **kwargs: object) -> list[str]:
            assert self.model_max_length <= 10**7  # clamped before encode()
            self.encoded.append(dict(kwargs))
            return text.split()

    tokenizer = HugeLimitTokenizer()
    assert safe_token_ids(tokenizer, "a b c") == ["a", "b", "c"]
    assert tokenizer.model_max_length == 10**7
    assert safe_token_count(tokenizer, "a b c") == 3
    # the windowing decision counts special tokens, like BERTScorer does
    assert tokenizer.encoded[0]["add_special_tokens"] is False
    assert tokenizer.encoded[1]["add_special_tokens"] is True


# -- compute_metrics wiring (E3-D: long pairs route through windows) --


def test_compute_metrics_routes_long_pair_through_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scorer, calls = make_jaccard_scorer()
    scorer._tokenizer = SimpleNamespace(  # type: ignore[attr-defined]
        encode=lambda text, **kw: word_tokenize(text),
        decode=word_decode,
    )
    monkeypatch.setattr(metrics, "_SCORERS", {})
    monkeypatch.setattr(
        metrics, "_load_bert_score", lambda: SimpleNamespace(BERTScorer=lambda **kw: scorer)
    )
    candidate = " ".join(f"c{i}" for i in range(1, 512))  # 511 tokens > 510
    reference = "c1"
    result = metrics.compute_metrics(
        candidate, reference, "en", metrics=("bertscore",), cache_dir=tmp_path
    )
    assert result["bertscore"] == pytest.approx(1 / 511)
    assert len(calls) == 4  # two window pairs, not one plain pair


def test_compute_metrics_windowed_false_falls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scorer, calls = make_jaccard_scorer()
    scorer._tokenizer = SimpleNamespace(  # type: ignore[attr-defined]
        encode=lambda text, **kw: word_tokenize(text),
        decode=word_decode,
    )
    monkeypatch.setattr(metrics, "_SCORERS", {})
    monkeypatch.setattr(
        metrics, "_load_bert_score", lambda: SimpleNamespace(BERTScorer=lambda **kw: scorer)
    )
    candidate = " ".join(f"c{i}" for i in range(1, 512))
    reference = "c1"
    result = metrics.compute_metrics(
        candidate, reference, "en", metrics=("bertscore",), cache_dir=tmp_path, windowed=False
    )
    assert result["bertscore"] == pytest.approx(1 / 511)  # plain Jaccard on full texts
    assert len(calls) == 2  # a single plain pair
