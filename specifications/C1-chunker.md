# C1: Source chunking

[Русский](C1-chunker_ru.md) · PLAN row C1 · Spec v1.4: §5.2 step 3b, §7.2 I3, A2 D2a

Goal: split the source into chunks of the level-0 hierarchy in `core/chunker.py`: respect sentence and paragraph boundaries, keep a token target, split oversized sentences, apply overlap (default 10% of the chunk size) and attach metadata (index, source span, position, level 0). Invariant I3: the union of chunk spans covers 100% of the input; overlaps are allowed, gaps are not.

## Dependencies

- B2: token counting (`TokenCounter.count` is injected as `counter: Callable[[str], int]`).
- A2 D2a: an oversized sentence is split hard at token boundaries (words may be cut) with a warning; such pieces carry no overlap between themselves.
- C2 (later): the planner is called with `chunk_size = usable`.

## Data model

```python
@dataclass(frozen=True)
class Chunk:
    index: int          # position in the chunk list (0-based)
    text: str           # payload, always == source[start:end]
    start: int          # char offset of the first payload char in the source
    end: int            # char offset one past the last payload char
    position: str       # "beginning" | "middle" | "end" (language-neutral; C2 localizes)
    level: int = 0
```

`ChunkPlanner(counter, chunk_size, overlap_ratio=0.1)` collects `warnings: list[str]` on the instance (hard splits); the engine (C2) copies them into `SummaryResult.warnings`. Constructor validates `chunk_size >= 1` and `0 <= overlap_ratio <= 0.25` (`InvalidConfigError`).

Module functions: `split_sentences(text) -> list[Span]` and `verify_coverage(chunks, text_len) -> bool`. `Span(start, end, paragraph_start: bool, hard: bool)`.

## Sentence splitting (C1-D2: battle-tested tokenizers, decided 2026-12-26)

`split_sentences(text, language)` routes by language: **EN → `nltk`'s
punkt_tab** tokenizer (`PunktTokenizer("english")`, pinned nltk version;
the ~200 KB standard punkt_tab english model is bundled in the wheel — A3
allows bundling small standard data files); **RU → `razdel.sentenize`**
(pinned version, the reference lightweight rule-based Russian tokenizer).
Rationale (developer's decision): punkt is validated by decades of nltk
users — stronger evidence than unit tests of a hand-written splitter — and
razdel is the best rule-based RU tokenizer; both stay rule-based (no neural
models), deterministic and offline-friendly. The hand-written splitter and
its two suppression heuristics (abbreviation list, initials) are retired.
Recorded behavior deltas: EN now splits after `e.g.`/`i.e.` without a
following comma (standard-English strictness, punkt's behavior — harmless
for chunking: units stay grammatical); the RU cases (abbreviations,
initials, quotes, ellipsis) behave as before under razdel. Unchanged: the
whitespace contract (each span swallows the trailing whitespace before the
next unit; punkt spans are normalized to it, razdel spans already include
it), paragraph detection (`\n+` blocks, `paragraph_start` on the block's
first unit) and the missing-punctuation contract (one span → hard split,
A2 D2a). Tokenizers are cached per language; both are deterministic given
the pinned versions. The E-stage runs used the old splitter — G-stage
reruns use the new one (recorded deviation).

Paragraphs: the text is split into blocks on `\n+`; the first sentence of each block carries `paragraph_start=True`.

An input with no sentence enders at all (missing punctuation) is a single sentence; if it exceeds `chunk_size`, it is hard-split (A2 D2a).

## Chunk assembly

Greedy, in source order:

1. Each sentence (or hard piece) is a unit. Oversized sentences are replaced by hard pieces of at most `chunk_size` tokens, obtained by bisecting char offsets so that each piece (except possibly the last) has exactly `chunk_size` tokens; every hard split adds a warning. Hard pieces have no overlap between themselves.
2. A chunk accumulates units while its token count stays ≤ `chunk_size` (never above: the payload must fit the budget; the §5.2 `±10%` tolerance is realized as: a chunk may close below 90% of `chunk_size` only when the next unit would not fit).
3. Paragraph preference: when a unit ends a paragraph and the chunk already has ≥ 90% of `chunk_size`, the chunk closes there instead of pulling in the next paragraph.
4. Overlap: for every chunk except the first, the payload starts with the trailing **sentences** of the previous chunk (hard pieces are skipped) as a **contiguous trailing window** with the largest total that does not exceed `overlap_tokens = round(chunk_size * overlap_ratio)`; picking stops at the first unit that does not fit — a non-contiguous set would stretch the chunk span over skipped middle units (regression 2026-12-24: heterogeneous book sentences produced leaf prompts larger than `max_input_tokens`). The overlap budget is reserved **inside** the chunk, so the payload never exceeds `chunk_size` (I1 wins over the overlap target). The chunk's `start` is the offset of its first payload sentence, so overlapping spans satisfy `chunks[i].start < chunks[i-1].end`.
5. The last chunk always ends at `len(text)`.

Metadata: `index` is the list position; `position` is `beginning` for index 0, `end` for the last chunk, `middle` otherwise (a single chunk is `beginning`); `level = 0`.

## Coverage invariant (I3)

`verify_coverage(chunks, text_len)` checks: `chunks[0].start == 0`, `chunks[-1].end == text_len`, and `chunks[i].start <= chunks[i-1].end` for every `i > 0`. Overlaps are allowed (`<`), gaps are not (`>`).

## Decisions recorded (C1-D1)

- Chunk payloads never exceed `chunk_size` tokens: the §5.2 `±10%` deviation applies to the lower tolerance of sentence-aligned closing, not to the budget (I1 wins).
- The budget and the 90% paragraph check use the **sum of per-unit token counts** (an upper bound: tokenizers can only merge tokens at boundaries, so `count(A+B) ≤ count(A)+count(B)`). Whole-string payloads are therefore never above the budget; the accounting is O(units), not O(text²). Boundary merges make the fill slightly conservative (a few percent on real texts).
- Overlap is duplicated source text (the payloads share tokens), not an extended read window; spans overlap accordingly.
- Hard pieces of one oversized sentence do not duplicate each other.
- Abbreviation and initial heuristics are a fixed set for 0.2.0; G1 may tune them.

## Testable examples

1. `split_sentences("Один. Два! Три?")` → three spans; same for `"One. Two! Three?"`.
2. Cyrillic enders: «Один… Два» splits after `…`.
3. Abbreviations do not split (razdel, RU): `"Напр. это т.д."` stays one
   sentence. punkt's EN strictness: `"We used e.g. this and i.e. that."`
   splits into four units (after `e.g.`/`i.e.` — recorded C1-D2 delta).
4. Initials: `"A. S. Pushkin wrote."` → one split, after the final dot.
5. Quotes: `"Он сказал: «Привет.» Затем ушёл."` → two sentences, the split after `».` sequence.
6. Missing punctuation: a 3000-token text without enders and `chunk_size=1000` → three hard pieces of 1000/1000/1000 tokens, one warning per hard split, concatenation == source.
7. Sizing: for every chunk of a mixed RU/EN text, `counter(chunk.text) <= chunk_size`; non-tail chunks have ≥ 90% of `chunk_size` whenever the next unit would not fit.
8. Paragraph preference: two paragraphs, the first ≥ 90% of `chunk_size` → the first chunk ends exactly at the paragraph boundary.
9. Overlap 0%: adjacent chunks are contiguous (`start == previous.end`), union covers the source.
10. Overlap 10% and 25%: adjacent spans overlap (`start < previous.end`); the payload prefix of chunk i equals the suffix of chunk i−1; no gaps; `verify_coverage` is true for 0/10/25% and for texts with oversized sentences.
11. `verify_coverage` is false for an injected gap (removed middle chunk) and for a non-zero first start.
12. Metadata: first chunk `position == "beginning"`, last `"end"`, middle ones `"middle"`; single chunk `"beginning"`; `level == 0`; `chunk.text == source[start:end]`.
13. Boundary markers: text with unique sentinel lines — every sentinel appears in exactly one chunk, sentinels of adjacent chunks are adjacent in source order.

## Acceptance (PLAN C1)

I3: the interval union covers 100% of the input. Boundary markers, Cyrillic, missing punctuation and 0/10/25% overlap are tested.
