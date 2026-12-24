"""E3: windowed BERTScore for long outputs (spec v1.4 §7.6, long-input limit).

Summaries longer than the embedder's 512-token limit are segmented into
510-token windows with stride 460 (overlap 50); window pairs are scored by the
E2 scorer and aggregated into a length-weighted F1. Окна считаются в токенах
того же токенизатора, которым эмбеддит скорер.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from itersum.exceptions import InvalidConfigError

WINDOW = 510
STRIDE = 460
_WINDOWED_TAG = f"bertscore-windowed:{WINDOW}/{STRIDE}"


def safe_token_ids(tokenizer: Any, text: str) -> list[Any]:
    """ID токенов без спецсимволов; безопасно для токенизаторов с
    ``model_max_length``-заглушкой (у DeBERTa-конфигов это 1e30 — новые
    transformers роняют ``encode()`` на таком лимите: OverflowError).
    """
    limit = getattr(tokenizer, "model_max_length", None)
    if limit is not None and limit > 10**8:
        tokenizer.model_max_length = 10**7  # sane cap; encode() ignores it anyway
    return list(tokenizer.encode(text, add_special_tokens=False))


def safe_token_count(tokenizer: Any, text: str) -> int:
    """Число токенов СО спецсимволами — тот же счёт, которым BERTScorer
    проверяет лимит 512 (решение об окнах обязано совпадать с ним)."""
    limit = getattr(tokenizer, "model_max_length", None)
    if limit is not None and limit > 10**8:
        tokenizer.model_max_length = 10**7
    return len(tokenizer.encode(text, add_special_tokens=True))


def _windows_and_weights(
    token_ids: Sequence[Any], window: int, stride: int
) -> tuple[list[list[Any]], list[int]]:
    """Нарезать токены на окна и вычислить novel-веса (E3-D2).

    Окно i занимает позиции ``[stride·i, min(stride·i + window, L))``;
    перекрытие засчитывается более раннему окну, поэтому novel-участок окна i
    начинается в ``stride·i + (window − stride)`` при i > 0. Веса (длины
    novel-участков) в сумме дают длину текста.
    """
    length = len(token_ids)
    if length == 0:
        return [], []
    if length <= window:
        return [list(token_ids)], [length]
    overlap = window - stride
    windows: list[list[Any]] = []
    novels: list[int] = []
    start = 0
    while start < length:
        end = min(start + window, length)
        windows.append(list(token_ids[start:end]))
        novel_start = start + (overlap if start > 0 else 0)
        novels.append(end - novel_start)
        start += stride
    return windows, novels


def _aligned_pairs(candidate_windows: int, reference_windows: int) -> list[tuple[int, int]]:
    """Пропорциональное выравнивание неравного числа окон (E3-D3).

    Окно кандидата i связывается с окнами эталона
    ``j ∈ [⌊i·R/C⌋, ⌈(i+1)·R/C⌉)`` — обе стороны покрыты полностью.
    """
    pairs: list[tuple[int, int]] = []
    for i in range(candidate_windows):
        low = (i * reference_windows) // candidate_windows
        high = -((-(i + 1) * reference_windows) // candidate_windows)  # ceil
        pairs.extend((i, j) for j in range(low, high))
    return pairs


def _aggregate(
    pair_f1: Sequence[float],
    cand_novels: Sequence[int],
    ref_novels: Sequence[int],
    pairs: Sequence[tuple[int, int]],
) -> float:
    """Длина-взвешенная свёртка оконных F1 с перенормировкой весов пар (E3-D4)."""
    cand_total = sum(cand_novels)
    ref_total = sum(ref_novels)
    weighted = 0.0
    weight_sum = 0.0
    for (i, j), f1 in zip(pairs, pair_f1, strict=False):
        weight = (cand_novels[i] / cand_total) * (ref_novels[j] / ref_total)
        weighted += weight * f1
        weight_sum += weight
    return weighted / weight_sum if weight_sum > 0.0 else 0.0


def _windowed_score(
    candidate: str,
    reference: str,
    scorer: Any,
    tokenize: Callable[[str], list[Any]],
    decode: Callable[[list[Any]], str],
    window: int,
    stride: int,
) -> float:
    if not candidate or not reference:
        return 0.0
    cand_windows, cand_novels = _windows_and_weights(tokenize(candidate), window, stride)
    ref_windows, ref_novels = _windows_and_weights(tokenize(reference), window, stride)
    if len(cand_windows) == 1 and len(ref_windows) == 1:
        _, _, f1 = scorer.score([candidate], [reference], verbose=False, batch_size=1)
        return float(f1[0])
    pairs = _aligned_pairs(len(cand_windows), len(ref_windows))
    cand_texts = [decode(cand_windows[i]) for i, _ in pairs]
    ref_texts = [decode(ref_windows[j]) for _, j in pairs]
    _, _, f1 = scorer.score(cand_texts, ref_texts, verbose=False, batch_size=len(pairs))
    return _aggregate([float(value) for value in f1], cand_novels, ref_novels, pairs)


def windowed_bertscore(
    candidate: str,
    reference: str,
    scorer: Any,
    window: int = WINDOW,
    stride: int = STRIDE,
    tokenize: Callable[[str], list[Any]] | None = None,
    decode: Callable[[list[Any]], str] | None = None,
) -> float:
    """Оконный BERTScore пары (кандидат, эталон) (E3).

    По умолчанию окна считаются токенизатором скорера (``scorer._tokenizer``,
    тот же, которым эмбеддит BERTScore). Пустая сторона даёт 0.0. Обе стороны
    короче ``window`` токенов → один вызов скорера на полных текстах.
    """
    if not candidate or not reference:
        return 0.0
    if tokenize is None or decode is None:
        tokenizer = getattr(scorer, "_tokenizer", None)
        if tokenizer is None:
            raise InvalidConfigError(
                "windowed BERTScore needs a scorer exposing a tokenizer "
                "(scorer._tokenizer); pass tokenize/decode explicitly or "
                "windowed=False to disable the long-output routing"
            )
        def tokenize(text: str) -> Any:
            return safe_token_ids(tokenizer, text)

        decode = tokenizer.decode
    return _windowed_score(candidate, reference, scorer, tokenize, decode, window, stride)
