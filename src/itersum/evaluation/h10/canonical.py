"""H10-D6a: canonical JSON and hex SHA-256.

Каноническая форма манифестов и артефактов: UTF-8, NFC, сортировка ключей,
``ensure_ascii=False``, ``separators=(',', ':')``, без NaN и завершающего LF.
Хеши — SHA-256 в шестнадцатеричном виде (H10-execution D6a).
"""

from __future__ import annotations

import hashlib
import json
import math
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any


def _assert_finite(value: Any) -> None:
    """Отклонить нестроковые ключи, NaN и бесконечности во вложенной структуре."""
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite float in canonical JSON")
    elif isinstance(value, Mapping):
        for key in value:
            if not isinstance(key, str):
                raise ValueError(f"non-string key {key!r} in canonical JSON")
        for item in value.values():
            _assert_finite(item)
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for item in value:
            _assert_finite(item)


def canonical_json(value: Any) -> str:
    """Серийализация в канонический JSON без завершающего LF."""
    _assert_finite(value)
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return unicodedata.normalize("NFC", text)


def sha256_hex(data: bytes) -> str:
    """Шестнадцатеричный SHA-256 байтов."""
    return hashlib.sha256(data).hexdigest()


def canonical_sha256(value: Any) -> str:
    """SHA-256 канонической формы значения."""
    return sha256_hex(canonical_json(value).encode("utf-8"))
