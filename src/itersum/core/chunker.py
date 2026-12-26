"""Level-0 source chunking (C1, spec v1.4 §5.2 step 3b, I3, A2 D2a).

Sentences are the split units, aligned to paragraph boundaries; the payload
never exceeds `chunk_size` tokens (I1 wins). Oversized sentences are
hard-split at token boundaries with a warning. Overlap duplicates trailing
sentences of the previous chunk inside the payload budget.

Sentence splitting (C1-D2) uses battle-tested tokenizers: nltk punkt_tab for
EN (the ~200 KB english model is bundled in the wheel, A3) and razdel for RU.
Both are rule-based, deterministic under pinned versions and offline-friendly.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import nltk
from razdel import sentenize

from itersum.exceptions import InvalidConfigError

# Bundled punkt_tab model (C1-D2, A3: small standard data ships in the wheel).
# Prepended so the bundled data wins over whatever else is on nltk.data.path.
_BUNDLED_NLTK_DATA = Path(__file__).resolve().parents[1] / "data" / "nltk_data"
if str(_BUNDLED_NLTK_DATA) not in nltk.data.path:
    nltk.data.path.insert(0, str(_BUNDLED_NLTK_DATA))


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


@functools.lru_cache(maxsize=1)
def _punkt_tokenizer() -> Any:
    """Cached nltk punkt_tab tokenizer for English (C1-D2)."""
    from nltk.tokenize.punkt import PunktTokenizer

    return PunktTokenizer("english")


def _raw_spans(text: str, language: str) -> list[tuple[int, int]]:
    """Raw sentence spans from the language's tokenizer (gaps may hold whitespace)."""
    if language == "en":
        tokenizer = _punkt_tokenizer()
        return list(tokenizer.span_tokenize(text))
    return [(span.start, span.stop) for span in sentenize(text)]


def _normalize_spans(text: str, raw: list[tuple[int, int]]) -> list[Span]:
    """Whitespace contract (C1): each span swallows the gap before the next unit;
    `paragraph_start` marks the first unit of a `\\n+` block."""
    spans: list[Span] = []
    for index, (unit_start, _unit_end) in enumerate(raw):
        end = raw[index + 1][0] if index + 1 < len(raw) else len(text)
        end = min(end, len(text))
        paragraph_start = unit_start > 0 and text[unit_start - 1] == "\n"
        spans.append(Span(unit_start, end, paragraph_start=paragraph_start))
    return spans


def split_sentences(text: str, language: str) -> list[Span]:
    """Tile `text` into sentence spans (C1-D2): punkt_tab (EN) / razdel (RU).

    Each span swallows the trailing whitespace before the next unit (razdel and
    punkt spans both exclude it); `paragraph_start` marks the first unit of a
    `\\n+` block. A text without enders is one span (A2 D2a handles oversize).
    """
    if not text:
        return []
    if language not in ("ru", "en"):
        raise InvalidConfigError(
            f"split_sentences: unknown language {language!r}; expected ru or en"
        )
    raw = _raw_spans(text, language)
    if not raw:
        return [Span(0, len(text))]
    return _normalize_spans(text, raw)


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
        *,
        language: str,
    ) -> None:
        if chunk_size < 1:
            raise InvalidConfigError(f"chunk_size: {chunk_size} must be >= 1")
        if not 0.0 <= overlap_ratio <= 0.25:
            raise InvalidConfigError(f"overlap_ratio: {overlap_ratio} outside [0.0, 0.25]")
        if language not in ("ru", "en"):
            raise InvalidConfigError(
                f"chunking: unknown text language {language!r}; expected ru or en"
            )
        self._counter = counter
        self._chunk_size = chunk_size
        self._overlap_ratio = overlap_ratio
        self._language = language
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
        for span in split_sentences(text, self._language):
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
