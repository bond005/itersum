"""F1: детерминированные непересекающиеся сплиты корпуса (F1-D1).

Разбиение по хэшу предложения с солью seed: повторные прогоны воспроизводят
те же наборы, добавление новых записей не двигает уже назначенные.
"""
from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, TypeVar

from itersum.exceptions import InvalidConfigError

Record = TypeVar("Record")

_TRAIN_SHARE = 0.80
_CALIBRATION_SHARE = 0.10
_ACCEPTANCE_SHARE = 0.10


@dataclass(frozen=True)
class Splits(Generic[Record]):
    """train / calibration / acceptance — попарно непересекающиеся наборы."""

    train: tuple[Record, ...]
    calibration: tuple[Record, ...]
    acceptance: tuple[Record, ...]


def _bucket(text: str, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}:{text}".encode()).digest()
    return digest[0]  # 0..255


def split_records(
    records: list[Record], seed: int, text_of: Callable[[Record], str]
) -> Splits[Record]:
    """Разбить записи по хэшу текста: 80/10/10, детерминированно по (seed, text).

    `text_of` извлекает текст записи (для SentenceRecord — поле `text`).
    Хэш распределяет записи по первым 256 значениям digest; границы долей
    фиксированы константами модуля.
    """
    if seed < 0:
        raise InvalidConfigError(f"split_records: seed must be >= 0, got {seed}")
    train: list[Record] = []
    calibration: list[Record] = []
    acceptance: list[Record] = []
    train_limit = int(256 * _TRAIN_SHARE)
    calibration_limit = train_limit + int(256 * _CALIBRATION_SHARE)
    for record in records:
        bucket = _bucket(text_of(record), seed)
        if bucket < train_limit:
            train.append(record)
        elif bucket < calibration_limit:
            calibration.append(record)
        else:
            acceptance.append(record)
    return Splits(
        train=tuple(train),
        calibration=tuple(calibration),
        acceptance=tuple(acceptance),
    )
