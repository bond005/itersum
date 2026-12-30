"""Result objects of the public API (B1, spec v1.4 §7.3, table 7)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from itersum.infra.client import Completion

# temperature, grammar, readability, composite (per candidate of one chunk)
CandidateScore = tuple[float, float, float, float]


@dataclass(frozen=True)
class LevelUsage:
    """Usage of one hierarchy level."""

    level: int
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_hits: int = 0
    rejected_candidates: int = 0
    accepted_candidates: int = 0


@dataclass(frozen=True)
class UsageStats:
    """Accumulated request and token usage of one run."""

    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_hits: int = 0
    per_level: tuple[LevelUsage, ...] = ()
    rejected_candidates: int = 0
    accepted_candidates: int = 0

    def add_completion(self, completion: Completion) -> UsageStats:
        """Accumulate one completion (B4): network calls count only on misses,
        tokens count for both misses and hits so a replay reports identical usage."""
        return UsageStats(
            requests=self.requests + (0 if completion.from_cache else 1),
            input_tokens=self.input_tokens + completion.prompt_tokens,
            output_tokens=self.output_tokens + completion.completion_tokens,
            cache_hits=self.cache_hits + (1 if completion.from_cache else 0),
            per_level=self.per_level,
            rejected_candidates=self.rejected_candidates,
            accepted_candidates=self.accepted_candidates,
        )


@dataclass(frozen=True)
class ChunkTrace:
    """A level's input chunk as recorded in the summary tree (C4)."""

    index: int
    text: str
    start: int
    end: int


@dataclass(frozen=True)
class SummaryTrace:
    """A produced summary with the link to its chunk (C4)."""

    chunk_index: int
    text: str
    retried: bool = False


@dataclass(frozen=True)
class LevelTrace:
    """One map level of the hierarchy (C4)."""

    level: int
    chunks: tuple[ChunkTrace, ...]
    summaries: tuple[SummaryTrace, ...]
    usage: LevelUsage


@dataclass(frozen=True)
class FinalTrace:
    """The final fold (C4)."""

    text: str
    usage: LevelUsage


@dataclass(frozen=True)
class SummaryTree:
    """The recorded hierarchy: map levels plus the final fold (C4)."""

    levels: tuple[LevelTrace, ...]
    final: FinalTrace


@dataclass(frozen=True)
class SummaryResult:
    """The result of one summarization run (spec v1.4 §7.3)."""

    text: str
    tree: SummaryTree | None = None
    usage: UsageStats = field(default_factory=UsageStats)
    candidate_scores: dict[int, dict[int, list[CandidateScore]]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    # E1-D6: structured markers of the forced reduction path. `forced_final`
    # means the hierarchy loop ended by stagnation or max_depth, not by the
    # merged text fitting `usable`; `input_truncated` means the merged text
    # was truncated to `usable` tokens before the final fold (A2 D2b). Both
    # stay False for a natural termination and for the single-pass path.
    forced_final: bool = False
    input_truncated: bool = False
