"""Model token counting per the A2 D3 ladder and budget arithmetic (I1).

The tiktoken encodings used by the ladder are bundled with the package
(`itersum/data/*.tiktoken`, taken from openai/tiktoken, MIT): counting is
fully offline, with no runtime downloads (A3).
"""

from __future__ import annotations

import base64
import importlib
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import tiktoken

from itersum.exceptions import BudgetViolationError, InvalidConfigError

# Tier 2 of the A2 D3 ladder: known proprietary / OpenAI-compatible models.
# A model name matches a prefix when it equals it or continues with "-" or ".",
# so "gpt-4" never captures "gpt-4o" or "gpt-4.1".
_ENCODING_BY_PREFIX: dict[str, tuple[str, ...]] = {
    "o200k_base": ("gpt-4o", "gpt-4.1", "chatgpt-4o", "o1", "o3", "o4", "gpt-5"),
    "cl100k_base": ("gpt-4", "gpt-4-turbo", "gpt-3.5-turbo", "text-embedding-3"),
}

_DATA_DIR = Path(__file__).resolve().parents[1] / "data"

# Pattern strings and special tokens are copied from tiktoken_ext/openai_public
# (openai/tiktoken, MIT) so that bundled counts equal `tiktoken.get_encoding`.
_PAT_STRS: dict[str, str] = {
    "cl100k_base": (
        r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s"""  # noqa: E501 - regex must stay byte-identical to upstream
    ),
    "o200k_base": "|".join(
        [
            r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
            r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
            r"""\p{N}{1,3}""",
            r""" ?[^\s\p{L}\p{N}]+[\r\n/]*""",
            r"""\s*[\r\n]+""",
            r"""\s+(?!\S)""",
            r"""\s+""",
        ]
    ),
}

_SPECIAL_TOKENS: dict[str, dict[str, int]] = {
    "cl100k_base": {
        "<|endoftext|>": 100257,
        "<|fim_prefix|>": 100258,
        "<|fim_middle|>": 100259,
        "<|fim_suffix|>": 100260,
        "<|endofprompt|>": 100276,
    },
    "o200k_base": {
        "<|endoftext|>": 199999,
        "<|endofprompt|>": 200018,
    },
}

_ENCODING_CACHE: dict[str, tiktoken.Encoding] = {}


def load_encoding(name: str) -> tiktoken.Encoding:
    """Return the bundled BPE encoding `name` (cl100k_base or o200k_base), offline."""
    if name not in _ENCODING_CACHE:
        raw = (_DATA_DIR / f"{name}.tiktoken").read_bytes()
        mergeable_ranks = {
            base64.b64decode(token): int(rank.decode())
            for line in raw.splitlines()
            for token, rank in (line.split(),)
        }
        _ENCODING_CACHE[name] = tiktoken.Encoding(
            name=name,
            pat_str=_PAT_STRS[name],
            mergeable_ranks=mergeable_ranks,
            special_tokens=_SPECIAL_TOKENS[name],
        )
    return _ENCODING_CACHE[name]


def _matches(model_name: str, prefix: str) -> bool:
    return (
        model_name == prefix
        or model_name.startswith(prefix + "-")
        or model_name.startswith(prefix + ".")
    )


def encoding_for_model(model_name: str) -> str | None:
    """Return the tiktoken encoding for a known proprietary model, or None."""
    for encoding, prefixes in _ENCODING_BY_PREFIX.items():
        if any(_matches(model_name, prefix) for prefix in prefixes):
            return encoding
    return None


class TokenCounter:
    """Counts tokens of the configured model following the A2 D3 ladder.

    Resolution is lazy: it happens on the first `count` call. The ladder is:

    1. `backend = "auto"` and the tokenizer name looks like a Hugging Face
       repository (`/` inside) and `transformers` is importable: the model's
       tokenizer is used directly; failures fall through silently.
    2. The model is a known proprietary model: tiktoken with the mapped
       encoding (bundled, offline).
    3. Otherwise: tiktoken with `cl100k_base` and `fallback_warning` set.
    """

    def __init__(
        self,
        backend: str = "auto",
        tokenizer_name: str | None = None,
        model_name: str = "",
    ) -> None:
        self._backend = backend
        self._tokenizer_name = tokenizer_name
        self._model_name = model_name
        self._counter: Callable[[str], int] | None = None
        self._truncator: Callable[[str, int], str] | None = None
        self._fallback_warning: str | None = None

    @property
    def fallback_warning(self) -> str | None:
        """Warning text when tier 3 (cl100k_base fallback) is active."""
        return self._fallback_warning

    def count(self, text: str) -> int:
        """Count tokens of `text`; deterministic for a fixed counter instance."""
        if self._counter is None:
            self._counter, self._truncator = self._resolve_pair()
        return self._counter(text)

    def truncate(self, text: str, limit: int) -> str:
        """First `limit` tokens of `text`, decoded back to a string (E1).

        Uses the same resolved tokenizer as `count`, so a truncated text never
        exceeds `limit` tokens of the configured counter.
        """
        if self._counter is None:
            self._counter, self._truncator = self._resolve_pair()
        assert self._truncator is not None
        return self._truncator(text, limit)

    def _resolve_pair(self) -> tuple[Callable[[str], int], Callable[[str, int], str]]:
        if self._backend in ("hf", "local"):
            return self._resolve_hf(required=True)
        if self._backend == "auto":
            name = self._tokenizer_name or self._model_name
            if "/" in name:
                try:
                    return self._resolve_hf(required=False)
                except (OSError, ValueError, ImportError):
                    pass  # silent fall to the tiktoken tiers (A2 D3)
            return self._resolve_tiktoken()
        if self._backend == "tiktoken":
            return self._resolve_tiktoken()
        raise InvalidConfigError(
            f"tokenizer.backend: unknown backend {self._backend!r}; "
            "expected auto, tiktoken, hf or local"
        )

    def _resolve_hf(
        self, required: bool
    ) -> tuple[Callable[[str], int], Callable[[str, int], str]]:
        try:
            transformers: Any = importlib.import_module("transformers")
        except ImportError:
            if required:
                raise InvalidConfigError(
                    "tokenizer.backend 'hf'/'local' requires the transformers package "
                    "(install the extra 'itersum[scoring]')"
                ) from None
            raise
        name = self._tokenizer_name or self._model_name
        try:
            tokenizer = transformers.AutoTokenizer.from_pretrained(name)
        except (OSError, ValueError) as exc:
            if required:
                raise InvalidConfigError(f"tokenizer: cannot load {name!r}") from exc
            raise

        def count_fn(text: str) -> int:
            return len(tokenizer(text, add_special_tokens=False)["input_ids"])

        def truncate_fn(text: str, limit: int) -> str:
            ids = tokenizer(text, add_special_tokens=False)["input_ids"]
            if len(ids) <= limit:
                # Без encode/decode: round-trip меняет пробельные символы и
                # ломает побайтовое совпадение веток на коротких документах
                # (кэш и сопоставимость; регрессия E8, 31.12.2026).
                return text
            return cast(str, tokenizer.decode(ids[:limit]))

        return count_fn, truncate_fn

    def _resolve_tiktoken(self) -> tuple[Callable[[str], int], Callable[[str, int], str]]:
        encoding = encoding_for_model(self._model_name)
        if encoding is None:
            encoding = "cl100k_base"
            self._fallback_warning = (
                f"tokenizer: unknown model {self._model_name!r}; counting with tiktoken cl100k_base"
            )
        encoder = load_encoding(encoding)

        def count_fn(text: str) -> int:
            return len(encoder.encode(text))

        def truncate_fn(text: str, limit: int) -> str:
            ids = encoder.encode(text)
            if len(ids) <= limit:
                return text  # короткий текст не перекодируется (см. выше)
            return encoder.decode(ids[:limit])

        return count_fn, truncate_fn


def compute_usable(
    max_input_tokens: int,
    max_completion_tokens: int,
    system_tokens: int,
    template_tokens: int,
) -> int:
    """Payload budget in tokens (A2 D1): input minus completion reserve and scaffolding."""
    return max_input_tokens - max_completion_tokens - system_tokens - template_tokens


def ensure_budget(prompt_tokens: int, max_input_tokens: int, max_completion_tokens: int) -> None:
    """Raise BudgetViolationError when invariant I1 would be violated; equality is allowed."""
    if prompt_tokens + max_completion_tokens > max_input_tokens:
        raise BudgetViolationError(
            f"prompt_tokens ({prompt_tokens}) + max_completion_tokens ({max_completion_tokens}) "
            f"exceeds max_input_tokens ({max_input_tokens})"
        )
