"""Candidate generation and pre-scoring rejection (D1, spec v1.4 §5.2 step 5, §7.4).

The selector generates N candidates with cycled temperatures, rejects
defective ones (empty, truncated, trailing repetition of the last sentence)
before scoring (D4) and recovers once at temperature 0.2 when all candidates
were rejected. For now the first non-rejected candidate in temperature order
wins; D4 replaces this with composite scoring.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from itersum.config import SummarizerConfig
from itersum.core.chunker import split_sentences
from itersum.exceptions import AllCandidatesRejectedError
from itersum.infra.client import CachedAsyncOpenAI, Completion
from itersum.result import CandidateScore
from itersum.scoring.composite import CompositeScorer


class _BatchScorer(Protocol):
    async def score_batch(self, texts: list[str]) -> list[tuple[float, float, float]]: ...


def reject_candidate(
    text: str,
    max_completion_tokens: int,
    counter: Callable[[str], int],
) -> str | None:
    """Return the rejection reason, or None when the candidate passes (D1-D1)."""
    if not text.strip():
        return "empty"
    if counter(text) == max_completion_tokens:
        return "truncated"
    spans = split_sentences(text)
    if spans:
        sentences = [text[span.start : span.end].strip() for span in spans]
        last = sentences[-1]
        run = 0
        for sentence in reversed(sentences):
            if sentence == last:
                run += 1
            else:
                break
        if run >= 3:
            return "repeated-final-sentence"
    return None


@dataclass(frozen=True)
class CandidateResult:
    """The outcome of one candidate selection round (D1/D4)."""

    text: str
    retried: bool
    completions: tuple[Completion, ...]
    rejected: tuple[str, ...]
    accepted: int = 0
    scores: tuple[CandidateScore, ...] = ()
    warnings: tuple[str, ...] = ()


class CandidateSelector:
    """Generates N candidates, rejects defective ones, recovers once, selects by score (D1/D4)."""

    def __init__(
        self,
        config: SummarizerConfig,
        client: CachedAsyncOpenAI,
        counter: Callable[[str], int],
        language: str,
        composite: _BatchScorer | None = None,
    ) -> None:
        self._config = config
        self._client = client
        self._counter = counter
        self._language = language
        self._composite = composite

    def _truncation_warning(self) -> str:
        return (
            f"final summary reached the completion limit "
            f"({self._config.max_completion_tokens} tokens); the output may be truncated"
        )

    async def select(
        self,
        messages: list[dict[str, str]],
        temperatures: tuple[float, ...],
        final: bool = False,
    ) -> CandidateResult:
        """Generate all candidates at `temperatures`, reject defective ones and
        select the winner by the composite score (I4: ties resolve to the lower
        temperature index). With one accepted candidate scoring is skipped; if
        all are rejected, one recovery candidate runs at temperature 0.2 (N=1);
        a rejected recovery candidate raises `AllCandidatesRejectedError`.

        ``final=True`` is the final-fold call (E6-D1): a completion of exactly
        `max_completion_tokens` tokens is accepted with a warning instead of
        being rejected, because the task budget is a hard cap.
        """
        completions: list[Completion] = []
        rejected: list[str] = []
        accepted: list[tuple[float, Completion, bool, tuple[str, ...]]] = []
        for temperature in temperatures:
            completion, network_retried = await self._complete_once(messages, temperature)
            completions.append(completion)
            reason = reject_candidate(
                completion.text, self._config.max_completion_tokens, self._counter
            )
            if reason is None:
                accepted.append((temperature, completion, network_retried, ()))
            elif final and reason == "truncated":
                accepted.append(
                    (temperature, completion, network_retried, (self._truncation_warning(),))
                )
            else:
                rejected.append(reason)
        if not accepted:
            completion, _ = await self._complete_once(messages, 0.2)
            completions.append(completion)
            reason = reject_candidate(
                completion.text, self._config.max_completion_tokens, self._counter
            )
            if reason is None:
                return CandidateResult(
                    text=completion.text,
                    retried=True,
                    completions=tuple(completions),
                    rejected=tuple(rejected),
                    accepted=0,
                )
            if final and reason == "truncated":
                return CandidateResult(
                    text=completion.text,
                    retried=True,
                    completions=tuple(completions),
                    rejected=tuple(rejected),
                    accepted=0,
                    warnings=(self._truncation_warning(),),
                )
            rejected.append(reason)
            raise AllCandidatesRejectedError(
                "all candidates were rejected and the recovery candidate failed "
                f"(reasons: {', '.join(rejected)})"
            )
        if len(accepted) == 1:
            temperature, completion, network_retried, warnings = accepted[0]
            return CandidateResult(
                text=completion.text,
                retried=network_retried,
                completions=tuple(completions),
                rejected=tuple(rejected),
                accepted=1,
                warnings=warnings,
            )
        if self._composite is None:
            self._composite = CompositeScorer(self._config, self._language)
        scored = await self._composite.score_batch(
            [completion.text for _, completion, _, _ in accepted]
        )
        scores: list[CandidateScore] = []
        best_index = 0
        for index, ((temperature, _, _, _), (grammar, readability, composite)) in enumerate(
            zip(accepted, scored, strict=True)
        ):
            scores.append((temperature, grammar, readability, composite))
            if composite > scores[best_index][3]:
                best_index = index  # strictly greater; ties keep the lower temperature
        winner = accepted[best_index]
        return CandidateResult(
            text=winner[1].text,
            retried=winner[2],
            completions=tuple(completions),
            rejected=tuple(rejected),
            accepted=len(accepted),
            scores=tuple(scores),
            warnings=winner[3],
        )

    async def _complete_once(
        self, messages: list[dict[str, str]], temperature: float
    ) -> tuple[Completion, bool]:
        """One candidate attempt with the C4 network retry (once, at 0.2);
        the flag reports whether the retry was used."""
        try:
            return (
                await self._client.complete(
                    messages,
                    temperature=temperature,
                    max_completion_tokens=self._config.max_completion_tokens,
                ),
                False,
            )
        except Exception:
            return (
                await self._client.complete(
                    messages,
                    temperature=0.2,
                    max_completion_tokens=self._config.max_completion_tokens,
                ),
                True,
            )
