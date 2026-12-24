"""B1 tests: SummaryResult and UsageStats structure."""

import pytest

from itersum.infra.client import Completion
from itersum.result import (
    FinalTrace,
    LevelUsage,
    SummaryResult,
    SummaryTree,
    UsageStats,
)


def test_usage_stats_defaults() -> None:
    usage = UsageStats()
    assert usage.requests == 0
    assert usage.input_tokens == 0
    assert usage.output_tokens == 0
    assert usage.cache_hits == 0
    assert usage.per_level == ()


def test_summary_result_defaults() -> None:
    result = SummaryResult(text="summary")
    assert result.text == "summary"
    assert result.tree is None
    assert result.usage == UsageStats()
    assert result.candidate_scores == {}
    assert result.warnings == []


def test_summary_tree_structure() -> None:
    tree = SummaryTree(levels=(), final=FinalTrace(text="t", usage=LevelUsage(level=0)))
    assert tree.levels == ()
    assert tree.final.text == "t"


def test_result_is_frozen() -> None:
    result = SummaryResult(text="summary")
    with pytest.raises(AttributeError):
        result.text = "changed"  # type: ignore[misc]


def test_level_usage_fields() -> None:
    level = LevelUsage(level=1, requests=3, input_tokens=100, output_tokens=40)
    assert (level.level, level.requests, level.input_tokens, level.output_tokens) == (1, 3, 100, 40)


def test_usage_stats_add_completion_miss_then_hit() -> None:
    miss = Completion(text="a", prompt_tokens=10, completion_tokens=20, from_cache=False)
    usage = UsageStats().add_completion(miss)
    assert (usage.requests, usage.cache_hits) == (1, 0)
    assert (usage.input_tokens, usage.output_tokens) == (10, 20)
    hit = Completion(text="a", prompt_tokens=10, completion_tokens=20, from_cache=True)
    usage = usage.add_completion(hit)
    assert (usage.requests, usage.cache_hits) == (1, 1)
    assert (usage.input_tokens, usage.output_tokens) == (20, 40)
    # Immutability: the original instance is untouched.
    assert UsageStats().requests == 0


def test_usage_stats_add_completion_counts_tokens_on_hits_only() -> None:
    hit = Completion(text="a", prompt_tokens=10, completion_tokens=20, from_cache=True)
    usage = UsageStats().add_completion(hit)
    assert (usage.requests, usage.cache_hits) == (0, 1)
    assert (usage.input_tokens, usage.output_tokens) == (10, 20)
