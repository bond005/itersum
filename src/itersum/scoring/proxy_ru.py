"""RU readability proxy heuristic (D3, spec v1.4 §7.4).

A pure-function combination of the mean sentence length in words, the share
of long words (> 6 characters) and the lexical diversity (type-token ratio).
Coefficients are defaults, documented as a heuristic; E7 validates them
against held-out human ratings (Blinova et al., 2022). No model calls, ever.
"""

from __future__ import annotations

from itersum.core.chunker import split_sentences

_SENTENCE_NORM = 25.0  # words per sentence beyond which the penalty saturates
_DEFAULT_WEIGHTS = (0.4, 0.3, 0.3)


def mean_words_per_sentence(text: str) -> float:
    """Mean number of whitespace-separated words per non-empty sentence."""
    spans = [span for span in split_sentences(text, "ru") if text[span.start : span.end].strip()]
    if not spans:
        return 0.0
    counts = [len(text[span.start : span.end].split()) for span in spans]
    return sum(counts) / len(counts)


def long_word_share(text: str) -> float:
    """Share of words longer than 6 characters (spec §7.4)."""
    words = text.split()
    if not words:
        return 0.0
    return sum(1 for word in words if len(word) > 6) / len(words)


def lexical_diversity(text: str) -> float:
    """Type-token ratio: unique words / total words."""
    words = text.split()
    if not words:
        return 0.0
    return len(set(words)) / len(words)


def proxy_readability(
    text: str,
    weights: tuple[float, float, float] = _DEFAULT_WEIGHTS,
) -> float:
    """RU readability in [0, 1]: 1 is the most readable (D3-D1)."""
    if not text.strip():
        return 0.0
    sentence_penalty = min(mean_words_per_sentence(text) / _SENTENCE_NORM, 1.0)
    long_penalty = long_word_share(text)
    diversity_penalty = 1.0 - lexical_diversity(text)
    penalty = (
        weights[0] * sentence_penalty + weights[1] * long_penalty + weights[2] * diversity_penalty
    )
    return max(0.0, min(1.0, 1.0 - penalty))
