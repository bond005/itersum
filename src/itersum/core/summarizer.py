"""IterativeSummarizer: the map-reduce engine (spec v1.4 §5, B5/C2/C3).

Single-pass mode (B5): a document within `usable` is summarized in one
request with N=1. The hierarchy (C2/C3): level 0 chunks the source; every
level summarizes concurrently and merges in source order with `[i]` markers;
summaries move to the next level without repeated overlap; `max_depth`, I2
progress and the forced final fold (A2 D2b) bound the recursion. best-of-N
with scoring lands in D1; the summary tree lands in C4.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass

from itersum.config import SummarizerConfig
from itersum.core.chunker import Chunk, ChunkPlanner, truncate_to_tokens
from itersum.core.selector import CandidateResult, CandidateSelector
from itersum.infra.client import CachedAsyncOpenAI
from itersum.infra.storage import DiskResponseCache, build_cache
from itersum.infra.tokens import TokenCounter, ensure_budget
from itersum.prompts import FOLD_INSTRUCTIONS, POSITION_WORDS, render_prompt
from itersum.result import (
    CandidateScore,
    ChunkTrace,
    FinalTrace,
    LevelTrace,
    LevelUsage,
    SummaryResult,
    SummaryTrace,
    SummaryTree,
    UsageStats,
)

_POSITION_INDEX = {"beginning": 0, "middle": 1, "end": 2}


@dataclass(frozen=True)
class LevelSummary:
    """Summary of one chunk of a level, in source order (C2)."""

    chunk_index: int
    text: str
    retried: bool = False


@dataclass(frozen=True)
class LevelResult:
    """Output of one hierarchy level (C2)."""

    level: int
    summaries: tuple[LevelSummary, ...]
    usage: LevelUsage
    candidate_scores: tuple[tuple[CandidateScore, ...], ...] = ()


def merge_level_with_spans(result: LevelResult) -> tuple[str, tuple[tuple[int, int], ...]]:
    """Merge level summaries with `[i]` markers and return the merged text
    together with the (start, end) span of every summary text inside it (C3)."""
    sections: list[str] = []
    spans: list[tuple[int, int]] = []
    position = 0
    for index, summary in enumerate(result.summaries):
        marker = f"[{summary.chunk_index + 1}] "
        sections.append(marker + summary.text)
        text_start = position + len(marker)
        spans.append((text_start, text_start + len(summary.text)))
        position += len(sections[-1]) + (2 if index < len(result.summaries) - 1 else 0)
    return "\n\n".join(sections), tuple(spans)


def merge_level(result: LevelResult) -> str:
    """Merge level summaries in source order with `[i]` markers (C2-D1)."""
    return merge_level_with_spans(result)[0]


class IterativeSummarizer:
    """Engine of the map-reduce loop; `client` is injectable for tests."""

    def __init__(self, config: SummarizerConfig, client: CachedAsyncOpenAI | None = None) -> None:
        self._config = config
        self._client = client
        self._cache: DiskResponseCache | None = None
        self._token_counter: TokenCounter | None = None

    async def summarize(self, text: str, question: str | None = None) -> SummaryResult:
        """Summarize `text`: single pass within `usable`, the hierarchy loop otherwise.

        ``question`` (E10-D1) подставляется в шаблоны как ``{question}``;
        дефолтные шаблоны его не используют, поведение не меняется.
        """
        config = self._config
        counter = self._counter()
        n = counter.count(text)
        usable = config.payload_usable(counter, question=question)
        if n <= usable:
            return await self._summarize_single(text, counter, question)

        warnings = self._base_warnings(counter)
        language = config.resolve_prompt_lang(text)
        planner = ChunkPlanner(counter.count, usable, config.overlap_ratio, language=language)
        chunks = planner.split(text)
        warnings.extend(planner.warnings)

        input_tokens = n
        level = 0
        merged = ""
        merged_tokens = 0
        forced_final = False
        per_level: list[LevelUsage] = []
        level_traces: list[LevelTrace] = []
        candidate_scores: dict[int, dict[int, list[CandidateScore]]] = {}
        while True:
            result = await self.process_level(chunks, level, question)
            per_level.append(result.usage)
            if config.trace:
                level_traces.append(self._make_level_trace(chunks, result))
            for summary, scores in zip(result.summaries, result.candidate_scores, strict=False):
                if scores:
                    candidate_scores.setdefault(level, {})[summary.chunk_index] = list(scores)
            merged, spans = merge_level_with_spans(result)
            merged_tokens = counter.count(merged)
            if merged_tokens <= usable:
                break
            compression = merged_tokens / input_tokens
            if compression >= config.min_compression_ratio or merged_tokens > input_tokens:
                forced_final = True
                warnings.append(
                    f"compression stagnation: level {level} shrank to {compression:.1%} "
                    f"(threshold {config.min_compression_ratio:.0%}); forcing the final fold"
                )
                break
            if level + 1 >= config.max_depth:
                forced_final = True
                break
            chunks = self._next_level_chunks(result, spans, usable, counter, level + 1, warnings)
            input_tokens = merged_tokens
            level += 1

        input_truncated = False
        if merged_tokens > usable:
            merged = truncate_to_tokens(merged, usable, counter.count)
            merged_tokens = counter.count(merged)
            input_truncated = True
            warnings.append("final fold input truncated to usable tokens (A2 D2b)")
        final_result = await self._final_pass(merged, counter, question)
        warnings.extend(final_result.warnings)
        final_completions = final_result.completions
        final_usage = LevelUsage(
            level=level + 1,
            requests=sum(0 if c.from_cache else 1 for c in final_completions),
            input_tokens=sum(c.prompt_tokens for c in final_completions),
            output_tokens=sum(c.completion_tokens for c in final_completions),
            cache_hits=sum(1 if c.from_cache else 0 for c in final_completions),
            rejected_candidates=len(final_result.rejected),
            accepted_candidates=final_result.accepted,
        )
        per_level.append(final_usage)
        warnings.extend(self._cache_warnings())
        if final_result.scores:
            candidate_scores.setdefault(level + 1, {})[0] = list(final_result.scores)
        tree = (
            SummaryTree(
                levels=tuple(level_traces),
                final=FinalTrace(text=final_result.text, usage=final_usage),
            )
            if config.trace
            else None
        )
        usage = UsageStats(
            requests=sum(entry.requests for entry in per_level),
            input_tokens=sum(entry.input_tokens for entry in per_level),
            output_tokens=sum(entry.output_tokens for entry in per_level),
            cache_hits=sum(entry.cache_hits for entry in per_level),
            per_level=tuple(per_level),
            rejected_candidates=sum(entry.rejected_candidates for entry in per_level),
            accepted_candidates=sum(entry.accepted_candidates for entry in per_level),
        )
        return SummaryResult(
            text=final_result.text,
            tree=tree,
            usage=usage,
            candidate_scores={},
            warnings=warnings,
            forced_final=forced_final,
            input_truncated=input_truncated,
        )

    async def process_level(
        self, chunks: Sequence[Chunk], level: int, question: str | None = None
    ) -> LevelResult:
        """Summarize all chunks of one level concurrently (C2).

        Phase 1 renders and budget-checks every prompt (I1 with the actual
        part numbers and positions) before any send; a violation raises
        `BudgetViolationError` with zero requests. Phase 2 sends the chunks
        via `asyncio.gather`, which returns results in source order regardless
        of completion order; the client's rate limiter caps simultaneity.
        """
        config = self._config
        if not chunks:
            return LevelResult(level=level, summaries=(), usage=LevelUsage(level=level))

        counter = self._counter()
        lang = config.resolve_prompt_lang("".join(chunk.text for chunk in chunks))
        position_words = POSITION_WORDS[lang]
        system = render_prompt(
            "system",
            lang,
            extra_prompts=config.extra_prompts,
            instruction=FOLD_INSTRUCTIONS[lang]["leaf"],
            question=question or config.question,
        )
        total = len(chunks)
        prompts: list[tuple[str, str]] = []
        for chunk in chunks:
            leaf = render_prompt(
                "leaf",
                lang,
                extra_prompts=config.extra_prompts,
                part=chunk.index + 1,
                total=total,
                position=position_words[_POSITION_INDEX[chunk.position]],
                text=chunk.text,
                question=question or "",
            )
            ensure_budget(
                counter.count(system + leaf),
                config.max_input_tokens,
                config.max_completion_tokens,
            )
            prompts.append((system, leaf))

        client = self._get_client()
        selector = CandidateSelector(config, client, counter.count, lang)
        results = await asyncio.gather(
            *(
                selector.select(
                    [
                        {"role": "system", "content": prompt_system},
                        {"role": "user", "content": leaf},
                    ],
                    config.temperatures_for(config.n_candidates),
                )
                for prompt_system, leaf in prompts
            )
        )
        summaries = tuple(
            LevelSummary(chunk_index=chunk.index, text=result.text, retried=result.retried)
            for chunk, result in zip(chunks, results, strict=True)
        )
        completions = tuple(completion for result in results for completion in result.completions)
        usage = LevelUsage(
            level=level,
            requests=sum(0 if completion.from_cache else 1 for completion in completions),
            input_tokens=sum(completion.prompt_tokens for completion in completions),
            output_tokens=sum(completion.completion_tokens for completion in completions),
            cache_hits=sum(1 if completion.from_cache else 0 for completion in completions),
            rejected_candidates=sum(len(result.rejected) for result in results),
            accepted_candidates=sum(result.accepted for result in results),
        )
        return LevelResult(
            level=level,
            summaries=summaries,
            usage=usage,
            candidate_scores=tuple(result.scores for result in results),
        )

    async def _summarize_single(
        self, text: str, counter: TokenCounter, question: str | None = None
    ) -> SummaryResult:
        result = await self._final_pass(text, counter, question)
        warnings = self._base_warnings(counter)
        warnings.extend(result.warnings)
        warnings.extend(self._cache_warnings())
        completions = result.completions
        usage = UsageStats(
            requests=sum(0 if completion.from_cache else 1 for completion in completions),
            input_tokens=sum(completion.prompt_tokens for completion in completions),
            output_tokens=sum(completion.completion_tokens for completion in completions),
            cache_hits=sum(1 if completion.from_cache else 0 for completion in completions),
            rejected_candidates=len(result.rejected),
            accepted_candidates=result.accepted,
        )
        tree = None
        if self._config.trace:
            tree = SummaryTree(
                levels=(),
                final=FinalTrace(
                    text=result.text,
                    usage=LevelUsage(
                        level=0,
                        requests=usage.requests,
                        input_tokens=usage.input_tokens,
                        output_tokens=usage.output_tokens,
                        cache_hits=usage.cache_hits,
                        rejected_candidates=usage.rejected_candidates,
                        accepted_candidates=usage.accepted_candidates,
                    ),
                ),
            )
        candidate_scores: dict[int, dict[int, list[CandidateScore]]] = {}
        if result.scores:
            candidate_scores[0] = {0: list(result.scores)}
        return SummaryResult(
            text=result.text,
            tree=tree,
            usage=usage,
            candidate_scores=candidate_scores,
            warnings=warnings,
        )

    async def _final_pass(
        self, text: str, counter: TokenCounter, question: str | None = None
    ) -> CandidateResult:
        """One final-fold round: render the final template, check I1, select a candidate."""
        config = self._config
        lang = config.resolve_prompt_lang(text)
        system = render_prompt(
            "system",
            lang,
            extra_prompts=config.extra_prompts,
            instruction=FOLD_INSTRUCTIONS[lang]["final"],
            question=question or config.question,
        )
        prompt = render_prompt(
            "final",
            lang,
            extra_prompts=config.extra_prompts,
            part=1,
            total=1,
            position=POSITION_WORDS[lang][0],
            text=text,
            question=question or "",
        )
        ensure_budget(
            counter.count(system + prompt),
            config.max_input_tokens,
            config.max_completion_tokens,
        )
        selector = CandidateSelector(config, self._get_client(), counter.count, lang)
        return await selector.select(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            config.temperatures_for(config.n_candidates_final),
        )

    def _next_level_chunks(
        self,
        result: LevelResult,
        spans: tuple[tuple[int, int], ...],
        usable: int,
        counter: TokenCounter,
        level: int,
        warnings: list[str],
    ) -> list[Chunk]:
        """Chunks of level k+1 from the summaries; overloaded summaries are
        re-split without overlap (A2 D2a); offsets refer to the merged text."""
        sub_planner = ChunkPlanner(
            counter.count, usable, overlap_ratio=0.0, language=self._config.language
        )
        chunks: list[Chunk] = []
        for summary, (start, end) in zip(result.summaries, spans, strict=True):
            if counter.count(summary.text) > usable:
                pieces = sub_planner.split(summary.text)
                warnings.extend(sub_planner.warnings)
                for piece in pieces:
                    chunks.append(
                        Chunk(
                            index=len(chunks),
                            text=piece.text,
                            start=start + piece.start,
                            end=start + piece.end,
                            position="beginning",
                            level=level,
                        )
                    )
            else:
                chunks.append(
                    Chunk(
                        index=len(chunks),
                        text=summary.text,
                        start=start,
                        end=end,
                        position="beginning",
                        level=level,
                    )
                )
        for index, chunk in enumerate(chunks):
            if index == 0:
                position = "beginning"
            elif index == len(chunks) - 1:
                position = "end"
            else:
                position = "middle"
            object.__setattr__(chunk, "position", position)
        return chunks

    @staticmethod
    def _make_level_trace(chunks: Sequence[Chunk], result: LevelResult) -> LevelTrace:
        return LevelTrace(
            level=result.level,
            chunks=tuple(
                ChunkTrace(index=chunk.index, text=chunk.text, start=chunk.start, end=chunk.end)
                for chunk in chunks
            ),
            summaries=tuple(
                SummaryTrace(
                    chunk_index=summary.chunk_index,
                    text=summary.text,
                    retried=summary.retried,
                )
                for summary in result.summaries
            ),
            usage=result.usage,
        )

    def _base_warnings(self, counter: TokenCounter) -> list[str]:
        warnings: list[str] = []
        if counter.fallback_warning is not None:
            warnings.append(counter.fallback_warning)
        return warnings

    def _cache_warnings(self) -> list[str]:
        return list(self._cache.warnings) if self._cache is not None else []

    def _counter(self) -> TokenCounter:
        """Один счётчик токенов на движок (B3/E5 регрессия).

        Раньше каждый вызов ``summarize`` строил новый ``TokenCounter`` и
        грузил HF-токенизатор заново: при конкурентном прогоне медицины
        (1000+ документов в одном gather) это давало десятки гигабайт и
        повторные 429 на Hub. Счётчик чистый (count/truncate без состояния),
        поэтому безопасно переиспользовать.
        """
        if self._token_counter is None:
            config = self._config
            self._token_counter = TokenCounter(
                backend=config.tokenizer.backend,
                tokenizer_name=config.tokenizer.name,
                model_name=config.client.model,
            )
        return self._token_counter

    def _get_client(self) -> CachedAsyncOpenAI:
        client = self._client
        if client is None:
            if self._cache is None:
                self._cache = build_cache(self._config.client.cache_dir)
            client = CachedAsyncOpenAI(self._config.client, cache=self._cache)
            self._client = client
        return client
