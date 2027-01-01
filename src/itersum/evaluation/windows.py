"""E3 (E3-D5): chunked full-matrix BERTScore for long pairs.

Pairs longer than the embedder's 512-token limit are scored by chunking each
side into model-sized pieces with overlap, assembling one embedding matrix per
side (every token contributes exactly one row; overlap tokens take the row
from the most central chunk), and running the paper's greedy token matching
(arxiv 1904.09675) over the complete token sets: precision = mean over
candidate tokens of the max cosine to a reference token, recall = the
symmetric mean over reference tokens, F1 = 2PR/(P+R). The retired windowed
algorithm (E3-D1..D4) is kept in the spec as the historical record.

Чанки считаются в токенах того же токенизатора, которым эмбеддит скорер;
материализуется матрица сходств float32 (наши пары не длиннее нескольких
тысяч токенов на сторону). Rescale применяет вызывающий (E4-D2) — функция
возвращает сырой F1.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from itersum.exceptions import InvalidConfigError

CHUNK = 510
OVERLAP = 50
# GTE: скрытые состояния слоёв 0..12 (0 — выход эмбеддингов). Константа
# лежит здесь, чтобы windows не импортировал gte (циклическая зависимость).
GTE_NUM_LAYERS = 12
_CHUNKED_TAG = f"bertscore-chunked:{CHUNK}/{OVERLAP}"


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
    проверяет лимит 512 (решение о чанках обязано совпадать с ним)."""
    limit = getattr(tokenizer, "model_max_length", None)
    if limit is not None and limit > 10**8:
        tokenizer.model_max_length = 10**7
    return len(tokenizer.encode(text, add_special_tokens=True))


def _chunk_spans(length: int, chunk: int, stride: int) -> list[tuple[int, int]]:
    """Полупромежутки чанков: ``[stride·i, min(stride·i + chunk, length))``
    (E3-D5). Сторона ≤ chunk токенов — один чанк; пустая — ноль чанков."""
    if length == 0:
        return []
    spans: list[tuple[int, int]] = []
    start = 0
    while start < length:
        end = min(start + chunk, length)
        spans.append((start, end))
        if end == length:
            break
        start += stride
    return spans


def _dedup_provenance(length: int, spans: Sequence[tuple[int, int]]) -> list[int]:
    """Для каждой позиции — индекс чанка, дающего её строку (E3-D5).

    Перекрытие отдаётся более центральному чанку: максимизируется
    ``min(p − start, end − p)``; при равенстве остаётся более ранний чанк.
    """
    provenance: list[int | None] = [None] * length
    for chunk_index, (start, end) in enumerate(spans):
        for position in range(start, end):
            current = provenance[position]
            if current is None:
                provenance[position] = chunk_index
                continue
            old_start, old_end = spans[current]
            old_centrality = min(position - old_start, old_end - position)
            new_centrality = min(position - start, end - position)
            if new_centrality > old_centrality:
                provenance[position] = chunk_index
    return [index for index in provenance if index is not None]


# Публичные планировщики для H10-D5a (веха 3): те же правила, что и у
# приватных функций выше; окна 510/460, центральность и ничья в пользу
# раннего окна, сборка чанков со спецтокенами (контракт H10-d6a-scoring).


def chunk_spans(length: int, chunk: int, stride: int) -> list[tuple[int, int]]:
    """Полупромежутки чанков ``[stride·i, min(stride·i + chunk, length))``.

    Публичный эквивалент ``_chunk_spans`` (H10-D5a): сторона ≤ chunk —
    один чанк; пустая — ноль чанков.
    """
    return _chunk_spans(length, chunk, stride)


def dedup_provenance(length: int, spans: Sequence[tuple[int, int]]) -> list[int]:
    """Для каждой позиции — индекс чанка, дающего её строку (H10-D5a).

    Публичный эквивалент ``_dedup_provenance``: перекрытие отдаётся более
    центральному чанку, при равенстве — более раннему.
    """
    return _dedup_provenance(length, spans)


def side_plan(
    ids: Sequence[Any],
    spans: Sequence[tuple[int, int]],
    provenance: Sequence[int],
    tokenizer: Any,
) -> tuple[list[list[Any]], list[tuple[int, int]]]:
    """Чанк-списки ID со спецтокенами и план строк стороны (H10-D5a).

    Публичный эквивалент ``_side_plan``: ``[CLS чанка 0]`` + содержательные
    позиции (дедуплицированные) + ``[SEP последнего чанка]``.
    """
    return _side_plan(ids, spans, provenance, tokenizer)


def _side_plan(
    ids: Sequence[Any],
    spans: Sequence[tuple[int, int]],
    provenance: Sequence[int],
    tokenizer: Any,
) -> tuple[list[list[Any]], list[tuple[int, int]]]:
    """Собрать чанк-списки ID со спецсимволами и план строк стороны (E3-D5).

    Строки по порядку: ``[CLS чанка 0]`` + содержательные позиции по порядку
    (дедуплицированные) + ``[SEP последнего чанка]``. Для стороны из одного
    чанка сборка тождественна ``tokenizer.encode(text, add_special_tokens=True)``.
    """
    builder = getattr(tokenizer, "build_inputs_with_special_tokens", None)
    if builder is None:
        cls = (
            tokenizer.cls_token_id
            if tokenizer.cls_token_id is not None
            else tokenizer.bos_token_id
        )
        sep = (
            tokenizer.sep_token_id
            if tokenizer.sep_token_id is not None
            else tokenizer.eos_token_id
        )

        def builder(ids: Sequence[Any]) -> list[Any]:
            return [cls, *ids, sep]

    chunks = [list(builder(ids[start:end])) for start, end in spans]
    plan: list[tuple[int, int]] = [(0, 0)]  # CLS первого чанка
    for position in range(len(ids)):
        chunk_index = provenance[position]
        start = spans[chunk_index][0]
        plan.append((chunk_index, 1 + position - start))
    plan.append((len(chunks) - 1, len(chunks[-1]) - 1))  # SEP последнего чанка
    return chunks, plan


def _embed_batch(scorer: Any, batch_ids: list[list[Any]]) -> tuple[Any, Any]:
    """Эмбеддить батч чанков конвейером bert_score (E3-D5).

    Возвращает ``(embeddings, mask)``: последнее скрытое состояние усечённой
    по слоям модели скорера (той же, что использует ``scorer.score``).
    """
    from bert_score.utils import bert_encode, padding

    pad_token = scorer._tokenizer.pad_token_id
    padded, _, mask = padding(batch_ids, pad_token)
    device = getattr(scorer, "device", None)
    if device is not None:
        padded = padded.to(device)
        mask = mask.to(device)
    embeddings = bert_encode(scorer._model, padded, attention_mask=mask, all_layers=False)
    return embeddings, mask


def _greedy_f1(
    candidate_rows: Any,
    reference_rows: Any,
    candidate_weights: Sequence[float],
    reference_weights: Sequence[float],
    block_rows: int | None = None,
) -> tuple[float, float, float]:
    """Жадный матчинг из статьи 1904.09675 (E3-D5, H9-D2): сырые P, R, F1.

    Веса воспроизводят idf-семантику bert_score без idf: содержательные токены
    имеют вес 1, CLS/SEP — вес 0 (они остаются целями матчинга, но не входят
    в агрегацию). ``block_rows`` включает поблочное вычисление матрицы
    косинусов с сохранением глобальных максимумов строк и столбцов —
    для больших матриц (до 8 192+ токенов на сторону, H9-D2). Результат
    совпадает с плотным вычислением.
    """
    import torch

    candidate_rows = torch.nn.functional.normalize(candidate_rows, dim=-1)
    reference_rows = torch.nn.functional.normalize(reference_rows, dim=-1)
    candidate_count = candidate_rows.shape[0]
    reference_count = reference_rows.shape[0]
    if block_rows is None or (candidate_count <= block_rows and reference_count <= block_rows):
        similarity = candidate_rows @ reference_rows.transpose(0, 1)
        candidate_max = similarity.max(dim=1).values
        reference_max = similarity.max(dim=0).values
    else:
        dtype = candidate_rows.dtype
        device = candidate_rows.device
        candidate_max = torch.full(
            (candidate_count,), float("-inf"), dtype=dtype, device=device
        )
        reference_max = torch.full(
            (reference_count,), float("-inf"), dtype=dtype, device=device
        )
        for row_start in range(0, candidate_count, block_rows):
            block = candidate_rows[row_start : row_start + block_rows]
            row_max = torch.full((block.shape[0],), float("-inf"), dtype=dtype, device=device)
            for column_start in range(0, reference_count, block_rows):
                columns = reference_rows[column_start : column_start + block_rows]
                similarity = block @ columns.transpose(0, 1)
                row_max = torch.maximum(row_max, similarity.max(dim=1).values)
                reference_max[column_start : column_start + block_rows] = torch.maximum(
                    reference_max[column_start : column_start + block_rows],
                    similarity.max(dim=0).values,
                )
            candidate_max[row_start : row_start + block_rows] = row_max
    candidate_weights_t = torch.as_tensor(
        candidate_weights, dtype=candidate_max.dtype, device=candidate_max.device
    )
    reference_weights_t = torch.as_tensor(
        reference_weights, dtype=reference_max.dtype, device=reference_max.device
    )
    precision = (candidate_max * candidate_weights_t).sum() / candidate_weights_t.sum()
    recall = (reference_max * reference_weights_t).sum() / reference_weights_t.sum()
    f1 = 2 * precision * recall / (precision + recall)
    if torch.isnan(f1):
        f1 = torch.zeros_like(f1)
    return float(precision), float(recall), float(f1)


def chunked_bertscore(
    candidate: str,
    reference: str,
    scorer: Any,
    tokenize: Callable[[str], list[Any]] | None = None,
    chunk: int = CHUNK,
    overlap: int = OVERLAP,
) -> float:
    """Сырой F1 пары через чанковый полноматричный матчинг (E3-D5).

    Пустая сторона даёт 0.0. Токенизация — явная ``tokenize`` или токенизатор
    скорера (``scorer._tokenizer``, тот же, которым эмбеддит BERTScore).
    """
    if not candidate or not reference:
        return 0.0
    tokenizer = getattr(scorer, "_tokenizer", None)
    if tokenizer is None:
        raise InvalidConfigError(
            "chunked BERTScore needs a scorer exposing a tokenizer "
            "(scorer._tokenizer); pass tokenize explicitly or use a "
            "bert_score BERTScorer"
        )
    if tokenize is None:
        def tokenize(text: str) -> Any:
            return safe_token_ids(tokenizer, text)

    candidate_ids = list(tokenize(candidate))
    reference_ids = list(tokenize(reference))
    if not candidate_ids or not reference_ids:
        return 0.0

    stride = chunk - overlap
    candidate_spans = _chunk_spans(len(candidate_ids), chunk, stride)
    reference_spans = _chunk_spans(len(reference_ids), chunk, stride)
    candidate_provenance = _dedup_provenance(len(candidate_ids), candidate_spans)
    reference_provenance = _dedup_provenance(len(reference_ids), reference_spans)
    candidate_chunks, candidate_plan = _side_plan(
        candidate_ids, candidate_spans, candidate_provenance, tokenizer
    )
    reference_chunks, reference_plan = _side_plan(
        reference_ids, reference_spans, reference_provenance, tokenizer
    )

    import torch

    embeddings, _ = _embed_batch(scorer, [*candidate_chunks, *reference_chunks])
    candidate_rows = torch.stack(
        [embeddings[chunk_index, row] for chunk_index, row in candidate_plan]
    )
    reference_rows = torch.stack(
        [
            embeddings[len(candidate_chunks) + chunk_index, row]
            for chunk_index, row in reference_plan
        ]
    )
    # Веса воспроизводят bert_score: CLS (первая строка) и SEP (последняя)
    # имеют idf-вес 0 — они остаются целями матчинга, но не агрегируются.
    candidate_weights = [0.0] + [1.0] * (len(candidate_plan) - 2) + [0.0]
    reference_weights = [0.0] + [1.0] * (len(reference_plan) - 2) + [0.0]
    _, _, f1 = _greedy_f1(candidate_rows, reference_rows, candidate_weights, reference_weights)
    return f1


# -- H9-D2: parameterized windows over a generic encoder ---------------------


def _content_weights(
    ids: Sequence[Any],
    plan: Sequence[tuple[int, int]],
    idf: Mapping[int, float] | None,
) -> list[float]:
    """Веса строк стороны (H9-D6): CLS/SEP — 0; содержательные токены — idf
    (или 1 при uniform); неизвестный токен — сглаживание 1."""
    content = []
    for position in range(len(ids)):
        token_id = ids[position]
        weight = 1.0
        if idf is not None and isinstance(token_id, int):
            weight = idf.get(token_id, 1.0)
        content.append(weight)
    return [0.0] + content + [0.0]


def _encode_side(
    ids: Sequence[Any],
    tokenizer: Any,
    encoder: Any,
    chunk: int,
    overlap: int,
    idf: Mapping[int, float] | None = None,
) -> tuple[Any, list[float]]:
    """Разбить сторону на окна, закодировать и собрать строки (H9-D2).

    Вмещающаяся сторона кодируется за один проход (один чанк); переполняющаяся
    — окнами с перекрытием, каждое содержимое-позиция входит в сборку ровно
    один раз (правила E3-D5). Возвращает ``(rows, weights)``: первая и
    последняя строки — CLS/SEP с весом 0, остальные — idf/1 (H9-D6).
    """
    import torch

    stride = chunk - overlap
    spans = _chunk_spans(len(ids), chunk, stride)
    provenance = _dedup_provenance(len(ids), spans)
    chunks, plan = _side_plan(ids, spans, provenance, tokenizer)
    embeddings = encoder.encode_ids(chunks)
    rows = torch.stack(
        [embeddings[chunk_index, row] for chunk_index, row in plan]
    )
    weights = _content_weights(ids, plan, idf)
    return rows, weights


def windowed_gte_match(
    candidate: str,
    reference: str,
    encoder: Any,
    limit: int,
    overlap: int = OVERLAP,
    block_rows: int = 4096,
    idf: Mapping[int, float] | None = None,
) -> tuple[float, float, float]:
    """Сырые (P, R, F1) пары через окна E3 с произвольным энкодером (H9-D2).

    ``limit`` — потолок длины стороны СО спецтокенами (для GTE: 512 или 8 192).
    Бюджет содержимого = limit − число спецтокенов; обрезание не выполняется.
    Пустая сторона даёт (0, 0, 0). Веса: содержательные токены — idf (или 1
    при uniform, H9-D6), спецтокены — 0 (правила E3-D5). Ошибки лимита —
    ``InvalidConfigError``.
    """
    if not candidate or not reference:
        return (0.0, 0.0, 0.0)
    tokenizer = getattr(encoder, "tokenizer", None)
    if tokenizer is None:
        raise InvalidConfigError(
            "windowed GTE matching needs an encoder exposing .tokenizer"
        )
    specials = getattr(encoder, "special_token_count", None)
    if specials is None:
        builder = getattr(tokenizer, "build_inputs_with_special_tokens", None)
        if builder is not None:
            specials = len(builder([]))
        else:
            specials = len(list(tokenizer.encode("", add_special_tokens=True)))
    chunk = limit - int(specials)
    if chunk <= 0:
        raise InvalidConfigError(
            f"limit {limit} is too small: the tokenizer adds {specials} "
            "special tokens, leaving no content budget"
        )
    if overlap >= chunk:
        raise InvalidConfigError(f"overlap {overlap} must be smaller than chunk {chunk}")

    candidate_ids = list(safe_token_ids(tokenizer, candidate))
    reference_ids = list(safe_token_ids(tokenizer, reference))
    if not candidate_ids or not reference_ids:
        return (0.0, 0.0, 0.0)

    candidate_rows, candidate_weights = _encode_side(
        candidate_ids, tokenizer, encoder, chunk, overlap, idf
    )
    reference_rows, reference_weights = _encode_side(
        reference_ids, tokenizer, encoder, chunk, overlap, idf
    )
    precision, recall, f1 = _greedy_f1(
        candidate_rows,
        reference_rows,
        candidate_weights,
        reference_weights,
        block_rows=block_rows,
    )
    return precision, recall, f1


def windowed_gte_match_layers(
    candidate: str,
    reference: str,
    encoder: Any,
    limit: int,
    overlap: int = OVERLAP,
    block_rows: int = 4096,
    idf: Mapping[int, float] | None = None,
) -> dict[int, tuple[float, float, float]]:
    """Сырые (P, R, F1) для ВСЕХ слоёв за один проход модели (H9-D3).

    Планирование окон и кодирование выполняются один раз; скрытые состояния
    всех слоёв берутся из одного forward (``GteEncoder.encode_ids_layers``),
    затем для каждого слоя — жадный матчинг с блочными максимумами. Число
    слоёв определяется энкодером (GTE — 0..12, BGE-M3 — 0..24). Правила те
    же, что у ``windowed_gte_match``.
    """
    if not candidate or not reference:
        return {}
    tokenizer = getattr(encoder, "tokenizer", None)
    if tokenizer is None:
        raise InvalidConfigError(
            "windowed GTE matching needs an encoder exposing .tokenizer"
        )
    specials = getattr(encoder, "special_token_count", None)
    if specials is None:
        builder = getattr(tokenizer, "build_inputs_with_special_tokens", None)
        if builder is not None:
            specials = len(builder([]))
        else:
            specials = len(list(tokenizer.encode("", add_special_tokens=True)))
    chunk = limit - int(specials)
    if chunk <= 0:
        raise InvalidConfigError(
            f"limit {limit} is too small: the tokenizer adds {specials} "
            "special tokens, leaving no content budget"
        )
    if overlap >= chunk:
        raise InvalidConfigError(f"overlap {overlap} must be smaller than chunk {chunk}")

    candidate_ids = list(safe_token_ids(tokenizer, candidate))
    reference_ids = list(safe_token_ids(tokenizer, reference))
    if not candidate_ids or not reference_ids:
        return {}

    stride = chunk - overlap
    candidate_spans = _chunk_spans(len(candidate_ids), chunk, stride)
    reference_spans = _chunk_spans(len(reference_ids), chunk, stride)
    candidate_provenance = _dedup_provenance(len(candidate_ids), candidate_spans)
    reference_provenance = _dedup_provenance(len(reference_ids), reference_spans)
    candidate_chunks, candidate_plan = _side_plan(
        candidate_ids, candidate_spans, candidate_provenance, tokenizer
    )
    reference_chunks, reference_plan = _side_plan(
        reference_ids, reference_spans, reference_provenance, tokenizer
    )

    import torch

    candidate_layers = encoder.encode_ids_layers(candidate_chunks)
    reference_layers = encoder.encode_ids_layers(reference_chunks)
    candidate_weights = _content_weights(candidate_ids, candidate_plan, idf)
    reference_weights = _content_weights(reference_ids, reference_plan, idf)
    result: dict[int, tuple[float, float, float]] = {}
    for layer in range(len(candidate_layers)):
        candidate_rows = torch.stack(
            [
                candidate_layers[layer][chunk_index, row]
                for chunk_index, row in candidate_plan
            ]
        )
        reference_rows = torch.stack(
            [
                reference_layers[layer][chunk_index, row]
                for chunk_index, row in reference_plan
            ]
        )
        result[layer] = _greedy_f1(
            candidate_rows,
            reference_rows,
            candidate_weights,
            reference_weights,
            block_rows=block_rows,
        )
    return result
