"""E3 tests (E3-D5): chunked full-matrix BERTScore — chunk spans, centrality
dedup, side assembly, hand-checkable DICE sums, routing and equivalence."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from itersum.evaluation import metrics
from itersum.evaluation.windows import (
    CHUNK,
    OVERLAP,
    _chunk_spans,
    _dedup_provenance,
    _side_plan,
    chunked_bertscore,
    safe_token_count,
    safe_token_ids,
)
from itersum.exceptions import InvalidConfigError

# -- stubs: integer word tokenizer + one-hot embedder ------------------------


class FakeTokenizer:
    """Integer ids: 0 = CLS, 1 = SEP, 2 = PAD, ≥ 3 words. Same id space as the
    one-hot embedder, so matching reduces to token overlap."""

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.words: list[str] = []
        self.cls_token_id = 0
        self.sep_token_id = 1
        self.pad_token_id = 2

    def _id(self, word: str) -> int:
        if word not in self.vocab:
            self.vocab[word] = len(self.words) + 3
            self.words.append(word)
        return self.vocab[word]

    def encode(self, text: str, **kwargs: Any) -> list[int]:
        ids = [self._id(word) for word in text.split()]
        if kwargs.get("add_special_tokens"):
            return [self.cls_token_id, *ids, self.sep_token_id]
        return ids

    def build_inputs_with_special_tokens(self, ids: list[int]) -> list[int]:
        return [self.cls_token_id, *list(ids), self.sep_token_id]


class OneHotModel:
    def __init__(self, tokenizer: FakeTokenizer) -> None:
        self.tokenizer = tokenizer
        self.forward_calls = 0

    def eval(self) -> None:
        pass

    def __call__(
        self, x: Any, attention_mask: Any = None, output_hidden_states: bool = False
    ) -> Any:
        import torch

        self.forward_calls += 1
        batch, length = x.shape
        size = len(self.tokenizer.words) + 3
        embeddings = torch.zeros(batch, length, size)
        embeddings.scatter_(2, x.unsqueeze(-1), 1.0)
        return (embeddings,)  # bert_encode reads out[0]


class OneHotScorer:
    """The chunked path reads scorer._tokenizer and scorer._model."""

    def __init__(self) -> None:
        self._tokenizer = FakeTokenizer()
        self._model = OneHotModel(self._tokenizer)
        self.forward_calls = 0


def word_ids(tokenizer: FakeTokenizer, text: str) -> list[int]:
    return tokenizer.encode(text, add_special_tokens=False)


def candidate_text(count: int) -> str:
    return " ".join(f"c{i}" for i in range(1, count + 1))


def reference_text(count: int) -> str:
    return " ".join(f"c{i}" for i in range(1, count + 1))


def chunked(candidate: str, reference: str, scorer: OneHotScorer) -> float:
    return chunked_bertscore(candidate, reference, scorer)


# -- pure helpers: spans, centrality dedup, side plan (E3-D5 examples 1-2) ---


def test_chunk_spans_single_and_tail() -> None:
    assert _chunk_spans(510, CHUNK, CHUNK - OVERLAP) == [(0, 510)]
    assert _chunk_spans(511, CHUNK, CHUNK - OVERLAP) == [(0, 510), (460, 511)]
    assert _chunk_spans(1200, CHUNK, CHUNK - OVERLAP) == [(0, 510), (460, 970), (920, 1200)]
    assert _chunk_spans(0, CHUNK, CHUNK - OVERLAP) == []


def test_centrality_dedup_handover_at_486() -> None:
    spans = _chunk_spans(511, CHUNK, CHUNK - OVERLAP)
    prov = _dedup_provenance(511, spans)
    # positions 0..459 only chunk 0; 460..485 keep chunk 0 (more central or tie
    # at 485); 486..509 take chunk 1; the tail 510 belongs to chunk 1 only.
    assert all(prov[p] == 0 for p in range(0, 460))
    assert all(prov[p] == 0 for p in range(460, 486))
    assert all(prov[p] == 1 for p in range(486, 511))
    assert prov[485] == 0  # exact tie -> earliest chunk
    assert prov[486] == 1  # handover


def test_side_plan_single_chunk_equals_official_encoding() -> None:
    tokenizer = FakeTokenizer()
    text = "one two three"
    ids = word_ids(tokenizer, text)
    spans = _chunk_spans(len(ids), CHUNK, CHUNK - OVERLAP)
    prov = _dedup_provenance(len(ids), spans)
    chunks, plan = _side_plan(ids, spans, prov, tokenizer)
    assert len(chunks) == 1
    assembled = [chunks[chunk_index][row] for chunk_index, row in plan]
    assert assembled == tokenizer.encode(text, add_special_tokens=True)


def test_side_plan_two_chunks() -> None:
    tokenizer = FakeTokenizer()
    ids = word_ids(tokenizer, candidate_text(511))
    spans = _chunk_spans(len(ids), CHUNK, CHUNK - OVERLAP)
    prov = _dedup_provenance(len(ids), spans)
    chunks, plan = _side_plan(ids, spans, prov, tokenizer)
    assert [chunk[0] for chunk in chunks] == [0, 0]  # CLS of each chunk
    # rows: CLS(chunk0), content 0..510 in order, SEP(chunk1)
    assert plan[0] == (0, 0)
    assert plan[-1] == (1, len(chunks[1]) - 1)
    assert plan[1] == (0, 1)  # content position 0 from chunk 0
    # position 485 (plan row 486): tie -> chunk 0, row 1 + 485
    assert plan[486] == (0, 486)
    # position 486 (plan row 487): handover -> chunk 1, row 1 + 486 - 460
    assert plan[487] == (1, 27)
    assert plan[511] == (1, 51)  # tail position 510 -> chunk 1


# -- hand-checkable scoring through one-hot embeddings (E3-D5 example 1) ----


def dice(candidate: str, reference: str) -> float:
    """Expected chunked F1 for one-hot embeddings: CLS/SEP rows carry idf
    weight 0 (bert_score semantics), so P = inter/n, R = inter/m,
    F1 = 2·inter/(n+m) — the plain DICE coefficient."""
    cand_words = set(candidate.split())
    ref_words = set(reference.split())
    inter = len(cand_words & ref_words)
    n, m = len(cand_words), len(ref_words)
    p = inter / n
    r = inter / m
    return 2 * p * r / (p + r)


def test_short_pair_matches_dice() -> None:
    scorer = OneHotScorer()
    candidate = candidate_text(510)
    reference = reference_text(20)
    assert chunked(candidate, reference, scorer) == pytest.approx(dice(candidate, reference))


def test_511_tail_participates() -> None:
    scorer = OneHotScorer()
    candidate = candidate_text(511)
    reference = "c1"
    expected = dice(candidate, reference)
    # inter=1 -> F = 2*1/(511+1) = 1/256
    assert expected == pytest.approx(1 / 256)
    assert chunked(candidate, reference, scorer) == pytest.approx(1 / 256)


def test_1200_token_hand_calculation() -> None:
    scorer = OneHotScorer()
    candidate = candidate_text(1200)
    reference = " ".join(
        [f"c{i}" for i in list(range(1, 21)) + list(range(461, 471)) + list(range(921, 931))]
    )
    assert chunked(candidate, reference, scorer) == pytest.approx(dice(candidate, reference))


def test_tail_token_only_matches_when_present() -> None:
    scorer = OneHotScorer()
    candidate = candidate_text(511)
    reference = "c511"
    # the tail token lives in chunk 1 and must participate in matching
    assert chunked(candidate, reference, scorer) == pytest.approx(1 / 256)


# -- degenerate and guard cases -------------------------------------------------


def test_empty_side_scores_zero() -> None:
    scorer = OneHotScorer()
    assert chunked("", "x", scorer) == 0.0
    assert chunked("x", "", scorer) == 0.0
    assert chunked("   ", "x", scorer) == 0.0
    assert scorer.forward_calls == 0


def test_missing_tokenizer_raises() -> None:
    with pytest.raises(InvalidConfigError, match="tokenizer"):
        chunked_bertscore("a", "b", SimpleNamespace())  # no _tokenizer attribute


def test_safe_token_ids_clamps_model_max_length() -> None:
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
    # the routing decision counts special tokens, like BERTScorer does
    assert tokenizer.encoded[0]["add_special_tokens"] is False
    assert tokenizer.encoded[1]["add_special_tokens"] is True


# -- compute_metrics wiring (E3-D5 example 5) ----------------------------------


def test_compute_metrics_routes_long_pair_through_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scorer = OneHotScorer()
    monkeypatch.setattr(metrics, "_SCORERS", {})
    monkeypatch.setattr(
        metrics, "_load_bert_score", lambda: SimpleNamespace(BERTScorer=lambda **kw: scorer)
    )
    candidate = candidate_text(511)  # 511 tokens > 510 -> chunked path
    reference = "c1"
    result = metrics.compute_metrics(
        candidate, reference, "en", metrics=("bertscore",), cache_dir=tmp_path
    )
    assert result["bertscore"] == pytest.approx(1 / 256)
    assert scorer._model.forward_calls > 0  # embeddings were computed


def test_compute_metrics_windowed_false_falls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class PlainScorer:
        def __init__(self) -> None:
            self.calls = 0

        def score(
            self, cands: list[str], refs: list[str], **kwargs: object
        ) -> tuple[object, object, list[float]]:
            assert kwargs.get("verbose") is False
            self.calls += len(cands)
            return None, None, [1.0 for _ in cands]

    scorer = PlainScorer()
    monkeypatch.setattr(metrics, "_SCORERS", {})
    monkeypatch.setattr(
        metrics, "_load_bert_score", lambda: SimpleNamespace(BERTScorer=lambda **kw: scorer)
    )
    result = metrics.compute_metrics(
        candidate_text(511),
        "c1",
        "en",
        metrics=("bertscore",),
        cache_dir=tmp_path,
        windowed=False,
    )
    assert result["bertscore"] == pytest.approx(1.0)  # plain scorer on full texts
    assert scorer.calls == 1


# -- equivalence with the official scorer (E3-D5 example 6, marked `model`) ----


@pytest.mark.model
def test_chunked_equals_official_scorer_on_short_pairs() -> None:
    """The chunked path must reproduce scorer.score on pairs that fit the
    embedder limit — the correctness gate of the long-path extension."""
    from bert_score import BERTScorer

    pairs: dict[str, tuple[str, str]] = {}
    sentence = "The committee reviewed the proposal and approved the budget for the next quarter."
    pairs["identical"] = (sentence, sentence)
    pairs["paraphrase"] = (
        sentence,
        "The panel examined the plan and endorsed the funding for the upcoming quarter.",
    )
    longish = " ".join([sentence] * 20)  # well below 510 tokens
    pairs["longish"] = (longish, longish)

    cases = [
        ("FacebookAI/roberta-large-mnli", 19, "en"),
        ("ai-forever/ru-en-RoSBERTa", 20, "ru"),
    ]
    for model, num_layers, lang in cases:
        scorer = BERTScorer(model_type=model, num_layers=num_layers, lang=lang)
        candidates = [value[0] for value in pairs.values()]
        references = [value[1] for value in pairs.values()]
        _, _, official = scorer.score(
            references, candidates, verbose=False, batch_size=len(candidates)
        )
        for (candidate, reference), expected in zip(pairs.values(), official, strict=False):
            ours = chunked_bertscore(candidate, reference, scorer)
            assert ours == pytest.approx(float(expected), abs=1e-4), (model, candidate[:30])
