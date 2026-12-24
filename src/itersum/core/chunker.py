"""Level-0 source chunking (C1, spec v1.4 §5.2 step 3b, I3, A2 D2a).

Sentences are the split units, aligned to paragraph boundaries; the payload
never exceeds `chunk_size` tokens (I1 wins). Oversized sentences are
hard-split at token boundaries with a warning. Overlap duplicates trailing
sentences of the previous chunk inside the payload budget.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from itersum.exceptions import InvalidConfigError

_SENTENCE_ENDERS = ".!?…"
_CLOSERS = "\"'»)]"

# Heuristics that suppress a split after the final dot (C1; tunable in G1).
_ABBREVIATION_RE = re.compile(
    r"(?i)\b(?:т\.е|т\.д|т\.п|напр|см|ср|др|гл|стр|e\.g|i\.e|etc|vs|cf|Mr|Mrs|Dr|Prof|approx)\."
)
_INITIAL_RE = re.compile(r"\b[А-ЯЁA-Z]\.")


@dataclass(frozen=True)
class Span:
    """One sentence (or hard piece) as a source interval."""

    start: int
    end: int
    paragraph_start: bool = False
    hard: bool = False


@dataclass(frozen=True)
class Chunk:
    """One level-0 chunk with source metadata (C1)."""

    index: int
    text: str
    start: int
    end: int
    position: str
    level: int = 0


def _protected_dots(text: str) -> set[int]:
    """Character indices of dots that must not end a sentence (heuristics)."""
    protected: set[int] = set()
    for pattern in (_ABBREVIATION_RE, _INITIAL_RE):
        for match in pattern.finditer(text):
            protected.add(match.end() - 1)
    return protected


def split_sentences(text: str) -> list[Span]:
    """Tile `text` into sentence spans; trailing whitespace joins the preceding span."""
    if not text:
        return []
    protected = _protected_dots(text)
    spans: list[Span] = []
    start = 0
    i = 0
    n = len(text)
    while i < n:
        if text[i] in _SENTENCE_ENDERS:
            ender_end = i
            while ender_end < n and text[ender_end] in _SENTENCE_ENDERS:
                ender_end += 1
            after = ender_end
            while after < n and text[after] in _CLOSERS:
                after += 1
            ender_is_all_dots = all(char == "." for char in text[i:ender_end])
            split_here = not (ender_is_all_dots and (ender_end - 1) in protected)
            if split_here and (after >= n or text[after].isspace()):
                end = after
                while end < n and text[end].isspace():
                    end += 1
                spans.append(Span(start, end))
                start = end
                i = end
                continue
        i += 1
    if start < n:
        spans.append(Span(start, n))
    for span in spans:
        if span.start > 0 and text[span.start - 1] == "\n":
            object.__setattr__(span, "paragraph_start", True)
    return spans


def _largest_prefix_within(text: str, size: int, counter: Callable[[str], int]) -> int:
    """Longest prefix of `text` with at most `size` tokens (bisect on chars)."""
    low, high = 1, len(text)
    while low < high:
        mid = (low + high + 1) // 2
        if counter(text[:mid]) <= size:
            low = mid
        else:
            high = mid - 1
    return low


def _hard_split(text: str, size: int, counter: Callable[[str], int]) -> list[str]:
    """Split an oversized sentence into token-sized pieces (A2 D2a)."""
    pieces: list[str] = []
    rest = text
    while counter(rest) > size:
        position = _largest_prefix_within(rest, size, counter)
        pieces.append(rest[:position])
        rest = rest[position:]
    pieces.append(rest)
    return pieces


def verify_coverage(chunks: Sequence[Chunk], text_len: int) -> bool:
    """I3: the union of chunk spans covers the whole source; overlaps allowed, gaps not."""
    if not chunks:
        return False
    if chunks[0].start != 0 or chunks[-1].end != text_len:
        return False
    return all(chunks[i].start <= chunks[i - 1].end for i in range(1, len(chunks)))


def truncate_to_tokens(text: str, size: int, counter: Callable[[str], int]) -> str:
    """Longest prefix of `text` within `size` tokens (A2 D2b, forced final fold)."""
    if counter(text) <= size:
        return text
    return text[: _largest_prefix_within(text, size, counter)]


class ChunkPlanner:
    """Greedy level-0 chunker with sentence/paragraph alignment and overlap (C1)."""

    def __init__(
        self,
        counter: Callable[[str], int],
        chunk_size: int,
        overlap_ratio: float = 0.1,
    ) -> None:
        if chunk_size < 1:
            raise InvalidConfigError(f"chunk_size: {chunk_size} must be >= 1")
        if not 0.0 <= overlap_ratio <= 0.25:
            raise InvalidConfigError(f"overlap_ratio: {overlap_ratio} outside [0.0, 0.25]")
        self._counter = counter
        self._chunk_size = chunk_size
        self._overlap_ratio = overlap_ratio
        self.warnings: list[str] = []

    def split(self, text: str) -> list[Chunk]:
        """Split `text` into level-0 chunks; empty input yields an empty list."""
        if not text:
            return []
        units = self._units(text)
        overlap_tokens = round(self._chunk_size * self._overlap_ratio)
        chunks: list[Chunk] = []
        chunk_unit_ids: list[list[int]] = []
        cursor = 0
        while cursor < len(units):
            if not chunk_unit_ids:
                payload: list[int] = []
                payload_tokens = 0
            else:
                payload, payload_tokens = self._overlap_units(
                    text, units, chunk_unit_ids[-1], overlap_tokens
                )
            first_new = cursor
            for unit_id in range(cursor, len(units)):
                unit_tokens = self._counter(text[units[unit_id].start : units[unit_id].end])
                if payload_tokens + unit_tokens > self._chunk_size:
                    break
                payload.append(unit_id)
                payload_tokens += unit_tokens
                cursor = unit_id + 1
                if (
                    payload_tokens >= 0.9 * self._chunk_size
                    and text[units[unit_id].end - 1] == "\n"
                ):
                    break  # paragraph preference: close at the paragraph boundary
            if first_new == cursor and cursor < len(units):
                # The overlap filled the budget; drop it and force one new unit
                # (units never exceed chunk_size, so this always fits).
                payload = [cursor]
                payload_tokens = self._counter(text[units[cursor].start : units[cursor].end])
                cursor += 1
            chunks.append(self._make_chunk(text, units, payload, len(chunks)))
            chunk_unit_ids.append(payload)
        for index, chunk in enumerate(chunks):
            if index == 0:
                position = "beginning"
            elif index == len(chunks) - 1:
                position = "end"
            else:
                position = "middle"
            object.__setattr__(chunk, "position", position)
        return chunks

    def _units(self, text: str) -> list[Span]:
        units: list[Span] = []
        for span in split_sentences(text):
            piece_text = text[span.start : span.end]
            if self._counter(piece_text) > self._chunk_size:
                pieces = _hard_split(piece_text, self._chunk_size, self._counter)
                offset = span.start
                for index, piece in enumerate(pieces):
                    units.append(
                        Span(
                            offset,
                            offset + len(piece),
                            paragraph_start=span.paragraph_start and index == 0,
                            hard=True,
                        )
                    )
                    offset += len(piece)
                self.warnings.extend(
                    f"chunker: hard split of an oversized sentence at char {span.start}"
                    for _ in range(len(pieces) - 1)
                )
            else:
                units.append(span)
        return units

    def _overlap_units(
        self,
        text: str,
        units: list[Span],
        previous_ids: list[int],
        overlap_tokens: int,
    ) -> tuple[list[int], int]:
        """Contiguous trailing window of non-hard sentences of the previous chunk
        with the largest total that does not exceed `overlap_tokens`.

        The window is contiguous: picking stops at the first unit that does not
        fit, otherwise skipped middle units would stretch the chunk span beyond
        `chunk_size` (C1 regression 2026-12-24: longbook books produced leaf
        prompts larger than `max_input_tokens`).
        """
        picked: list[int] = []
        total = 0
        for unit_id in reversed(previous_ids):
            if units[unit_id].hard:
                continue
            unit_tokens = self._counter(text[units[unit_id].start : units[unit_id].end])
            if total + unit_tokens > overlap_tokens:
                break
            picked.append(unit_id)
            total += unit_tokens
        picked.reverse()
        return picked, total

    def _make_chunk(self, text: str, units: list[Span], payload: list[int], index: int) -> Chunk:
        start = units[payload[0]].start
        end = units[payload[-1]].end
        return Chunk(index=index, text=text[start:end], start=start, end=end, position="beginning")
