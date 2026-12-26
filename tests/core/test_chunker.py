"""C1 tests: sentence splitting, chunk assembly, overlap, I3 coverage."""

from collections.abc import Callable
from math import ceil

import pytest

from itersum.core.chunker import ChunkPlanner, Span, split_sentences, verify_coverage
from itersum.exceptions import InvalidConfigError
from itersum.infra.tokens import TokenCounter

COUNTER = TokenCounter(model_name="gpt-4o-mini")  # o200k, deterministic


def planner(
    chunk_size: int,
    overlap_ratio: float = 0.1,
    counter: Callable[[str], int] = COUNTER.count,
    language: str = "ru",
) -> ChunkPlanner:
    return ChunkPlanner(counter, chunk_size, overlap_ratio, language=language)


def spaced_words(n: int) -> str:
    return " ".join(f"слово{i}" for i in range(n))


class _SizedCounter:
    """Счётчик с заранее заданными размерами токенов по содержимому слайсов."""

    def __init__(self, mapping: dict[str, int]) -> None:
        self._mapping = mapping

    def __call__(self, text: str) -> int:
        return self._mapping[text]


class TestSentenceSplitting:
    def test_ru_and_en_sentence_endings(self) -> None:
        assert split_sentences("Один. Два! Три?", "ru") == [
            Span(0, 6, False, False),
            Span(6, 11, False, False),
            Span(11, 15, False, False),
        ]
        assert [span.end - span.start for span in split_sentences("One. Two! Three?", "en")] == [
            5,
            5,
            6,
        ]

    def test_cyrillic_ellipsis_ends_a_sentence(self) -> None:
        spans = split_sentences("Один… Два", "ru")
        assert len(spans) == 2
        assert spans[0].end == 6

    def test_abbreviations_do_not_split(self) -> None:
        assert len(split_sentences("Напр. это т.д.", "ru")) == 1
        # C1-D2: punkt строже самописного сплиттера — «e.g.» без запятой
        # завершает предложение («i.e.» остаётся защищён в списке сокращений).
        assert len(split_sentences("We used e.g. this and i.e. that.", "en")) == 3

    def test_initials_do_not_split(self) -> None:
        assert len(split_sentences("A. S. Pushkin wrote.", "en")) == 1

    def test_closing_quotes_after_the_ender(self) -> None:
        spans = split_sentences("Он сказал: «Привет.» Затем ушёл.", "ru")
        assert len(spans) == 2

    def test_missing_punctuation_is_one_sentence(self) -> None:
        assert len(split_sentences("слово слово слово", "ru")) == 1
        assert len(split_sentences("no punctuation here", "en")) == 1

    def test_paragraph_start_flags(self) -> None:
        spans = split_sentences("Первый.\n\nВторой.", "ru")
        assert len(spans) == 2
        assert spans[0].paragraph_start is False
        assert spans[1].paragraph_start is True

    def test_unknown_language_rejected(self) -> None:
        with pytest.raises(InvalidConfigError, match="language"):
            split_sentences("Один. Два.", "de")

    def test_span_is_frozen(self) -> None:
        span = Span(0, 5)
        with pytest.raises(AttributeError):
            span.start = 1  # type: ignore[misc]


class TestChunkAssembly:
    def test_chunks_never_exceed_the_budget(self) -> None:
        text = ". ".join(f"Предложение номер {i} содержит факты" for i in range(200)) + "."
        chunks = planner(chunk_size=200, overlap_ratio=0.0).split(text)
        assert len(chunks) > 1
        for chunk in chunks:
            assert COUNTER.count(chunk.text) <= 200

    def test_non_tail_chunks_fill_at_least_90_percent(self) -> None:
        text = ". ".join(f"Предложение номер {i} содержит факты" for i in range(200)) + "."
        chunks = planner(chunk_size=200, overlap_ratio=0.0).split(text)
        spans = split_sentences(text, "ru")
        for chunk in chunks[:-1]:
            units = [span for span in spans if chunk.start <= span.start < chunk.end]
            unit_sum = sum(COUNTER.count(text[span.start : span.end]) for span in units)
            assert unit_sum >= 0.9 * 200

    def test_oversized_sentence_is_hard_split_with_warning(self) -> None:
        text = spaced_words(600)  # no punctuation: one sentence
        instance = planner(chunk_size=100, overlap_ratio=0.0)
        chunks = instance.split(text)
        expected = ceil(COUNTER.count(text) / 100)
        assert len(chunks) == expected
        assert "".join(chunk.text for chunk in chunks) == text
        for chunk in chunks[:-1]:
            assert COUNTER.count(chunk.text) == 100
        assert len(instance.warnings) == expected - 1

    def test_paragraph_boundary_is_preferred(self) -> None:
        first = ". ".join(f"Первый абзац предложение {i}" for i in range(40)) + "."
        second = ". ".join(f"Второй абзац предложение {i}" for i in range(40)) + "."
        text = first + "\n\n" + second
        spans = split_sentences(text, "ru")
        first_end = len(first) + 2
        first_units = [s for s in spans if s.end <= first_end]
        first_sum = sum(COUNTER.count(text[s.start : s.end]) for s in first_units)
        second_first = next(s for s in spans if s.start >= first_end)
        second_first_tokens = COUNTER.count(text[second_first.start : second_first.end])
        # size: the first paragraph is >= 90% and the next sentence would still
        # fit, so the paragraph-preference rule is what closes the chunk.
        size = first_sum + second_first_tokens + 5
        assert 0.9 * size <= first_sum
        chunks = planner(chunk_size=size, overlap_ratio=0.0).split(text)
        assert chunks[0].text == first + "\n\n"

    def test_overlap_zero_chunks_are_contiguous(self) -> None:
        text = ". ".join(f"Предложение {i}" for i in range(100)) + "."
        chunks = planner(chunk_size=200, overlap_ratio=0.0).split(text)
        for previous, current in zip(chunks, chunks[1:], strict=False):
            assert current.start == previous.end

    @pytest.mark.parametrize("ratio", [0.1, 0.25])
    def test_overlap_duplicates_trailing_sentences(self, ratio: float) -> None:
        text = ". ".join(f"Предложение номер {i}" for i in range(200)) + "."
        chunks = planner(chunk_size=200, overlap_ratio=ratio).split(text)
        overlap_tokens = round(200 * ratio)
        for previous, current in zip(chunks, chunks[1:], strict=False):
            assert current.start < previous.end  # spans overlap
            prefix = current.text[: current.text.index("Предложение номер", 3)]
            assert previous.text.endswith(prefix) or prefix in previous.text
            actual = COUNTER.count(prefix)
            assert 0 < actual <= overlap_tokens  # reserved inside the payload budget

    def test_verify_coverage_true_for_all_overlaps(self) -> None:
        text = ". ".join(f"Предложение номер {i}" for i in range(200)) + "."
        for ratio in (0.0, 0.1, 0.25):
            chunks = planner(chunk_size=200, overlap_ratio=ratio).split(text)
            assert verify_coverage(chunks, len(text)) is True

    def test_overlap_units_are_contiguous(self) -> None:
        # Хвост предыдущего чанка: 50 + 250 + 100; бюджет перекрытия 150.
        # Набор с наибольшей суммой «впритык» взял бы [50, 100] через пропуск
        # юнита в 250 токенов — span чанка раздулся бы. Перекрытие обязано
        # быть сплошным хвостовым окном и останавливаться на первом
        # непоместившемся юните.
        text = "a" * 50 + "b" * 250 + "c" * 100
        spans = [
            Span(0, 50, False, False),
            Span(50, 300, False, False),
            Span(300, 400, False, False),
        ]
        counter = _SizedCounter({"a" * 50: 50, "b" * 250: 250, "c" * 100: 100})
        instance = planner(chunk_size=1000, overlap_ratio=0.0, counter=counter)
        picked, total = instance._overlap_units(text, spans, [0, 1, 2], 150)  # noqa: SLF001
        assert picked == [2]
        assert total == 100

    def test_chunks_never_exceed_chunk_size_with_heterogeneous_sentences(self) -> None:
        # Крупный юнит (200) в середине хвоста чанка: несмежное перекрытие
        # раздуло бы следующий чанк сверх бюджета (регрессия C1: longbook-книги
        # давали листовые промпты больше max_input_tokens).
        sizes = [700, 50, 200, 50, *([50] * 30)]
        sentences = [f"{'w' * (10 + index)}" for index in range(len(sizes))]
        text = ". ".join(sentences) + "."
        spans = split_sentences(text, "en")
        mapping = {text[s.start : s.end]: size for s, size in zip(spans, sizes, strict=True)}
        chunks = planner(
            chunk_size=1000, overlap_ratio=0.2, counter=_SizedCounter(mapping), language="en"
        ).split(text)
        for chunk in chunks:
            inside = sum(
                mapping[text[s.start : s.end]]
                for s in spans
                if s.start >= chunk.start and s.end <= chunk.end
            )
            assert inside <= 1000

    def test_verify_coverage_true_with_oversized_sentences(self) -> None:
        text = spaced_words(600)
        chunks = planner(chunk_size=100, overlap_ratio=0.1).split(text)
        assert verify_coverage(chunks, len(text)) is True

    def test_verify_coverage_detects_a_gap(self) -> None:
        text = ". ".join(f"Предложение номер {i}" for i in range(200)) + "."
        chunks = planner(chunk_size=200, overlap_ratio=0.0).split(text)
        assert verify_coverage(chunks[1:], len(text)) is False

    def test_verify_coverage_detects_nonzero_first_start(self) -> None:
        text = ". ".join(f"Предложение номер {i}" for i in range(200)) + "."
        chunks = planner(chunk_size=200, overlap_ratio=0.0).split(text)
        shifted = [chunks[0]]  # simulate a chunk list starting later
        assert verify_coverage(shifted, len(text)) is False

    def test_metadata_positions_and_level(self) -> None:
        text = ". ".join(f"Предложение номер {i}" for i in range(200)) + "."
        chunks = planner(chunk_size=200, overlap_ratio=0.0).split(text)
        assert chunks[0].position == "beginning"
        assert chunks[-1].position == "end"
        assert all(chunk.position == "middle" for chunk in chunks[1:-1])
        assert all(chunk.level == 0 for chunk in chunks)
        assert all(chunk.text == text[chunk.start : chunk.end] for chunk in chunks)

    def test_single_chunk_is_beginning(self) -> None:
        chunks = planner(chunk_size=1000, overlap_ratio=0.1).split("Короткий текст.")
        assert len(chunks) == 1
        assert chunks[0].position == "beginning"

    def test_empty_input_yields_no_chunks(self) -> None:
        assert planner(chunk_size=100).split("") == []
        assert split_sentences("", "ru") == []

    def test_verify_coverage_rejects_empty_chunks(self) -> None:
        assert verify_coverage([], 10) is False

    def test_overlap_is_dropped_when_it_would_block_progress(self) -> None:
        # «Дом» — одиночный o200k-токен; заглавная буква нужна razdel, чтобы
        # увидеть границу предложения (RU-конвенция).
        short = "Дом " * 9 + "."
        big = "Дом " * 80 + "."
        assert 8 <= COUNTER.count(short) <= 15  # calibration guards
        assert 70 <= COUNTER.count(big) <= 95
        text = f"{short} {short} {big} {short}"
        chunks = planner(chunk_size=100, overlap_ratio=0.25).split(text)
        assert len(chunks) == 3
        # The overlap would have filled the budget; it is dropped for progress.
        assert chunks[1].start == chunks[0].end
        assert big in chunks[1].text
        assert verify_coverage(chunks, len(text)) is True

    def test_sentinel_markers_stay_ordered_and_unique(self) -> None:
        paragraphs = [
            f"МАРКЕР-{i}\nПредложение номер {i} одно.\nПредложение номер {i} два."
            for i in range(30)
        ]
        text = "\n\n".join(paragraphs)
        chunks = planner(chunk_size=150, overlap_ratio=0.0).split(text)
        found = [i for chunk in chunks for i in range(30) if f"МАРКЕР-{i}\n" in chunk.text]
        assert found == sorted(found)
        assert len(found) == len(set(found)) == 30


class TestValidation:
    def test_chunk_size_must_be_positive(self) -> None:
        with pytest.raises(InvalidConfigError, match="chunk_size"):
            planner(chunk_size=0)

    def test_overlap_ratio_range(self) -> None:
        with pytest.raises(InvalidConfigError, match="overlap_ratio"):
            planner(chunk_size=100, overlap_ratio=0.26)
