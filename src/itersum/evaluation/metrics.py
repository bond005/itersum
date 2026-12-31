"""E2: offline evaluation metrics (spec v1.4 §7.6, table 9).

``compute_metrics`` returns ROUGE-1/2/L (``rouge_score``, stemmer) and
BERTScore for RU/EN text pairs. Scorers load lazily; per-pair scores are cached
on disk keyed by (candidate, reference, metric, configuration hash), so a
changed model, layer or baseline invalidates previously cached numbers.

Аннотации публичных функций даны на русском и английском языках.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from itersum.config import detect_language
from itersum.evaluation.gte import (
    BGE_LIMIT,
    BGE_MODEL,
    BGE_NUM_LAYERS,
    BGE_REVISION,
    GTE_LIMIT,
    GTE_MODEL,
    GTE_NUM_LAYERS,
    GTE_REVISION,
    load_bge_encoder,
    load_gte_encoder,
)
from itersum.evaluation.windows import (
    _CHUNKED_TAG,
    CHUNK,
    OVERLAP,
    chunked_bertscore,
    safe_token_count,
    windowed_gte_match,
)
from itersum.exceptions import InvalidConfigError

_LANGUAGES = ("ru", "en", "auto")
_METRICS = ("rouge-1", "rouge-2", "rouge-l", "bertscore")
_ROUGE_KEYS = {"rouge-1": "rouge1", "rouge-2": "rouge2", "rouge-l": "rougeL"}
# Cache-key tag for the ROUGE path; bumped when the implementation changes.
# rouge-score:3 — the RU tokenizer stems with the Russian Snowball stemmer (E2-D3).
_ROUGE_IMPLEMENTATION = "rouge-score:3"

_UNICODE_SPLIT_RE = re.compile(r"[^\w]+", re.UNICODE)

_RU_STEMMER: Any | None = None


def _ru_stemmer() -> Any:
    """Русский Snowball-стеммер (ленивый импорт; extra [eval], E2-D3)."""
    global _RU_STEMMER
    if _RU_STEMMER is None:
        import snowballstemmer  # ленивый extra

        _RU_STEMMER = snowballstemmer.stemmer("russian")
    return _RU_STEMMER


class _UnicodeRougeTokenizer:
    """rouge_score-совместимый токенизатор, сохраняющий юникодные буквы (E7-D2, E2-D3).

    Дефолтный токенизатор rouge_score режет всё вне [a-z0-9] — включая
    кириллицу, — поэтому RU-совпадения были бы пустыми. Стемминг Портера
    отключён намеренно: стеммер англоязычный. Вместо него токены проходят
    русский Snowball-стеммер (E2-D3): словоформы («книга/книги/книгой»)
    сворачиваются к одной основе, и обе стороны пары проходят один конвейер,
    так что скоры остаются симметричными и сравнимыми.
    """

    def tokenize(self, text: str) -> list[str]:
        normalized = _UNICODE_SPLIT_RE.sub(" ", text.lower())
        tokens = [token for token in normalized.split() if token]
        stemmer = _ru_stemmer()
        return [stemmer.stemWord(token) for token in tokens]

# Spec v1.4 table 9: language-specific BERTScore configurations. The EN
# default deviates from table 9's deberta-xlarge-mnli (recorded in PLAN):
# bert_score's own model2layers pins roberta-large-mnli at layer 19, and the
# pinned deberta revision ships a legacy .bin checkpoint plus a tokenizer with
# model_max_length=1e30 — both break modern torch/transformers stacks.
_DEFAULT_MODEL = {
    "ru": ("ai-forever/ru-en-RoSBERTa", 20),
    "en": ("FacebookAI/roberta-large-mnli", 19),
}
_BUNDLED_BASELINE = Path(__file__).with_name("data") / "bertscore_baseline_ru.json"

_SCORERS: dict[tuple[str, ...], Any] = {}


@dataclass(frozen=True)
class BertsConfig:
    """Конфигурация BERTScore (спецификация v1.4, §7.6, таблица 9; H9-D2).

    ``None``-поля разрешаются по языку; ``rescale_with_baseline=True``
    применяет бейзлайн одинаково к обоим языкам (E4): RU использует
    поставляемый файл бейзлайна, EN — официальный бейзлайн bert_score для
    настроенной модели.

    H9-D2 (GTE): ``encoder="gte"`` включает ``Alibaba-NLP/gte-multilingual-base``;
    ``revision`` закрепляет ревизию весов, ``max_tokens`` — лимит стороны со
    спецтокенами (512 или 8 192), ``overlap`` — перекрытие окон,
    ``precision="fp32"`` — точность вычислений. Для GTE обязательно явное
    ``num_layers`` (0 = выход эмбеддингов, 1..12 — слои); rescale требует
    явного ``baseline_path`` — константы E4 принадлежат старым моделям.

    H9-D6 (веса): ``weighting="idf"`` включает idf-веса содержательных
    токенов (таблица JSON ``{id_токена: вес}`` из ``idf_table``); uniform —
    прежнее поведение. Таблица входит в кэш-идентичность своим хешем.
    """

    model: str | None = None
    num_layers: int | None = None
    rescale_with_baseline: bool = False
    baseline_path: str | None = None
    encoder: str = "bert-score"
    revision: str | None = None
    max_tokens: int | None = None
    overlap: int = OVERLAP
    precision: str = "fp32"
    weighting: str = "uniform"
    idf_table: str | None = None


def resolve_berts_config(berts_config: BertsConfig | None, lang: str) -> BertsConfig:
    """Заполнить языковые значения по умолчанию (таблица 9, H9-D2)."""
    model, num_layers = _DEFAULT_MODEL[lang]
    if berts_config is None:
        return BertsConfig(model=model, num_layers=num_layers)
    if berts_config.encoder == "bert-score":
        if berts_config.revision is not None or berts_config.max_tokens is not None:
            raise InvalidConfigError(
                "revision and max_tokens require encoder='gte' (H9-D2)"
            )
        if berts_config.weighting != "uniform" or berts_config.idf_table is not None:
            raise InvalidConfigError(
                "idf weighting requires encoder='gte' (H9-D6)"
            )
        return BertsConfig(
            model=berts_config.model or model,
            num_layers=berts_config.num_layers or num_layers,
            rescale_with_baseline=berts_config.rescale_with_baseline,
            baseline_path=berts_config.baseline_path,
        )
    if berts_config.encoder not in ("gte", "bge-m3"):
        raise InvalidConfigError(
            f"encoder: {berts_config.encoder!r}; expected 'bert-score', 'gte' "
            "or 'bge-m3'"
        )
    model_name = GTE_MODEL if berts_config.encoder == "gte" else BGE_MODEL
    model_revision = GTE_REVISION if berts_config.encoder == "gte" else BGE_REVISION
    model_layers = GTE_NUM_LAYERS if berts_config.encoder == "gte" else BGE_NUM_LAYERS
    default_limit = GTE_LIMIT if berts_config.encoder == "gte" else BGE_LIMIT
    if berts_config.model not in (None, model_name):
        raise InvalidConfigError(
            f"{berts_config.encoder} supports only model {model_name!r}; "
            f"got {berts_config.model!r}"
        )
    if berts_config.num_layers is None or not 0 <= berts_config.num_layers <= model_layers:
        raise InvalidConfigError(
            f"{berts_config.encoder} requires an explicit num_layers in "
            f"0..{model_layers} (0 = embedding output)"
        )
    if berts_config.precision != "fp32":
        raise InvalidConfigError(
            f"{berts_config.encoder} precision: {berts_config.precision!r}; "
            "expected 'fp32'"
        )
    max_tokens = (
        berts_config.max_tokens if berts_config.max_tokens is not None else default_limit
    )
    if max_tokens <= 0:
        raise InvalidConfigError(f"max_tokens: {max_tokens}; expected a positive limit")
    if berts_config.overlap < 0:
        raise InvalidConfigError(
            f"overlap: {berts_config.overlap}; expected a non-negative number"
        )
    if berts_config.weighting not in ("uniform", "idf"):
        raise InvalidConfigError(
            f"weighting: {berts_config.weighting!r}; expected 'uniform' or 'idf'"
        )
    if berts_config.weighting == "idf" and berts_config.idf_table is None:
        raise InvalidConfigError(
            "weighting='idf' requires idf_table (path to the JSON table)"
        )
    return BertsConfig(
        model=model_name,
        num_layers=berts_config.num_layers,
        rescale_with_baseline=berts_config.rescale_with_baseline,
        baseline_path=berts_config.baseline_path,
        encoder=berts_config.encoder,
        revision=berts_config.revision or model_revision,
        max_tokens=max_tokens,
        overlap=berts_config.overlap,
        precision=berts_config.precision,
        weighting=berts_config.weighting,
        idf_table=berts_config.idf_table,
    )


def _resolved_baseline_path(berts_config: BertsConfig, lang: str) -> str | None:
    """Путь бейзлайна rescale: явный путь > поставляемый RU-файл > официальный EN."""
    if not berts_config.rescale_with_baseline:
        return None
    if berts_config.baseline_path is not None:
        return berts_config.baseline_path
    if lang == "ru":
        return str(_BUNDLED_BASELINE)
    return None  # EN: BERTScorer сам ищет официальный бейзлайн для модели


def _sha256_file(path: Path) -> str:
    try:
        data = path.read_bytes()
    except OSError as exc:
        hint = ""
        if path == _BUNDLED_BASELINE:
            hint = "; generate it with scripts/generate_ru_baseline.py (E4)"
        raise FileNotFoundError(f"rescale baseline file {path} is missing ({exc}){hint}") from exc
    return hashlib.sha256(data).hexdigest()


def berts_config_hash(berts_config: BertsConfig | None, lang: str) -> str:
    """sha256 канонической конфигурации скорера (E2-D4, H9-D2).

    Смена модели, слоя или файла бейзлайна меняет хеш и тем самым
    инвалидирует закэшированные скоры. Хеш обязан попадать в каждый отчёт,
    публикующий числа BERTScore. Легаси-путь (``encoder="bert-score"``)
    вычисляет ровно тот же хеш, что и до H9; GTE-путь включает язык, модель,
    ревизию, слой, точность, лимит, перекрытие, правила сборки и сопоставления,
    версию реализации и параметры rescale с хешем файла бейзлайна.
    """
    resolved = resolve_berts_config(berts_config, lang)
    if resolved.encoder in ("gte", "bge-m3"):
        return _gte_config_hash(resolved, lang)
    baseline: str | None = None
    if resolved.rescale_with_baseline:
        path = _resolved_baseline_path(resolved, lang)
        baseline = "official" if path is None else _sha256_file(Path(path))
    payload = json.dumps(
        {
            "model": resolved.model,
            "num_layers": resolved.num_layers,
            "rescale_with_baseline": resolved.rescale_with_baseline,
            "baseline": baseline,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


_GTE_IMPLEMENTATION = "bertscore-gte:2"


def _gte_config_hash(resolved: BertsConfig, lang: str) -> str:
    """Полная кэш-идентичность GTE-пути (H9-D2): язык, модель, ревизия, слой,
    точность, веса, лимит, перекрытие, правила сборки и сопоставления,
    версия реализации и rescale с хешем файла бейзлайна."""
    baseline: str | None = None
    if resolved.rescale_with_baseline:
        if resolved.baseline_path is None:
            raise InvalidConfigError(
                "GTE rescale requires an explicit baseline_path: "
                "the E4 constants belong to the legacy models"
            )
        baseline = _sha256_file(Path(resolved.baseline_path))
    payload = json.dumps(
        {
            "implementation": _GTE_IMPLEMENTATION,
            "lang": lang,
            "model": resolved.model,
            "revision": resolved.revision,
            "num_layers": resolved.num_layers,
            "precision": resolved.precision,
            "max_tokens": resolved.max_tokens,
            "overlap": resolved.overlap,
            "weighting": resolved.weighting,
            "idf_table": (
                _sha256_file(Path(resolved.idf_table))
                if resolved.weighting == "idf" and resolved.idf_table is not None
                else None
            ),
            "assembly": "e3-centrality-dedup",
            "matching": "greedy-cosine-1904.09675",
            "rescale_with_baseline": resolved.rescale_with_baseline,
            "baseline": baseline,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def preprocess_for_rouge(text: str, lang: str) -> str:
    """Предобработка текста для ROUGE (E7-D2).

    RU: нижний регистр, схлопывание пробелов, удаление пунктуации — чтобы
    совпадения на кириллице были непустыми. EN: тождество — числа остаются
    сравнимыми с опубликованными результатами ROUGE.
    """
    if lang == "ru":
        kept = (char for char in text.lower() if char.isalnum() or char.isspace())
        return " ".join("".join(kept).split())
    return text


# -- lazy optional imports (E2-D7) --


def _load_bert_score() -> Any:
    if importlib.util.find_spec("bert_score") is None:
        raise ImportError("BERTScore requires the itersum[eval] extra: pip install 'itersum[eval]'")
    import bert_score

    return bert_score


def _load_rouge_score() -> Any:
    if importlib.util.find_spec("rouge_score") is None:
        raise ImportError("ROUGE requires the itersum[eval] extra: pip install 'itersum[eval]'")
    import rouge_score
    from rouge_score import rouge_scorer  # noqa: F401  (binds the attribute on the module)

    assert rouge_scorer is not None
    return rouge_score


def _get_bert_scorer(berts_config: BertsConfig, lang: str) -> Any:
    key = ("bert", berts_config_hash(berts_config, lang))
    scorer = _SCORERS.get(key)
    if scorer is None:
        module = _load_bert_score()
        # E4-D2: rescale applied by the caller, never by bert_score — its
        # baseline_path reader can only consume tsv tables, while the bundled
        # RU baseline is JSON (verified crash: pd.read_csv(...).iloc[layer]).
        scorer = module.BERTScorer(
            model_type=berts_config.model,
            num_layers=berts_config.num_layers,
            lang=lang,
        )
        _SCORERS[key] = scorer
    return scorer


def _bert_rescale_baseline(berts_config: BertsConfig, lang: str, scorer: Any) -> float | None:
    """Значение F1-бейзлайна для rescale (E4-D2): None, если rescale выключен.

    ru → среднее поставляемого JSON-бейзлайна; en → официальный пометричный
    бейзлайн модели (свойство ``baseline_vals`` скорера, колонка F1); явный
    ``baseline_path`` для en — tsv-строка слоя, как её читает bert_score.
    """
    if not berts_config.rescale_with_baseline:
        return None
    if lang == "ru":
        path = _resolved_baseline_path(berts_config, lang)
        if path is None:
            raise InvalidConfigError("RU rescale requires the bundled baseline file")
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return float(data["mean"])
    if berts_config.baseline_path is not None:
        import pandas  # type: ignore[import-untyped]

        row = (
            pandas.read_csv(berts_config.baseline_path)
            .iloc[berts_config.num_layers]
            .to_numpy()[1:]
        )
        return float(row[2])
    baseline = getattr(scorer, "baseline_vals", None)
    if baseline is None:
        raise InvalidConfigError(
            f"no official BERTScore rescale baseline for model "
            f"{berts_config.model!r}; pass an explicit baseline_path"
        )
    return float(baseline[2])


def _apply_bert_rescale(f1: float, berts_config: BertsConfig, lang: str, scorer: Any) -> float:
    """Единый rescale обоих путей BERTScore (E4-D2): (f1 − b) / (1 − b)."""
    baseline = _bert_rescale_baseline(berts_config, lang, scorer)
    if baseline is None:
        return f1
    return (f1 - baseline) / (1 - baseline)


def _get_rouge_scorer(lang: str) -> Any:
    key = ("rouge", lang, _ROUGE_IMPLEMENTATION)
    scorer = _SCORERS.get(key)
    if scorer is None:
        module = _load_rouge_score()
        tokenizer = _UnicodeRougeTokenizer() if lang == "ru" else None
        scorer = module.rouge_scorer.RougeScorer(
            ["rouge1", "rouge2", "rougeL"], use_stemmer=True, tokenizer=tokenizer
        )
        _SCORERS[key] = scorer
    return scorer


# -- disk cache (E2-D6) --


def _eval_cache_dir(cache_dir: str | os.PathLike[str] | None) -> Path | None:
    if cache_dir is not None:
        return Path(cache_dir)
    env = os.environ.get("ITERSUM_EVAL_CACHE")
    if env:
        return Path(env)
    return Path.home() / ".cache" / "itersum" / "eval-cache"


def _cache_key(metric: str, version: str, candidate: str, reference: str) -> str:
    payload = json.dumps(
        [metric, version, candidate, reference], ensure_ascii=False, sort_keys=True
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _cache_get(cache: Path | None, key: str) -> float | None:
    if cache is None:
        return None
    try:
        data = json.loads((cache / f"{key}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    value = data.get("value")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _cache_put(cache: Path | None, key: str, value: float) -> None:
    if cache is None:
        return
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"{key}.json"
    temporary = cache / f".{key}.{os.getpid()}.tmp"
    temporary.write_text(json.dumps({"value": value}), encoding="utf-8")
    # конкурентный процесс мог уже записать это значение (общий кэш)
    with contextlib.suppress(FileNotFoundError):
        os.replace(temporary, target)


# -- pair normalization (E2-D1) --


def _normalize_pairs(
    candidates: str | Sequence[str], references: str | Sequence[str]
) -> tuple[list[str], list[str]]:
    cand_list = [candidates] if isinstance(candidates, str) else list(candidates)
    ref_list = [references] if isinstance(references, str) else list(references)
    if not cand_list or not ref_list:
        raise ValueError("candidates and references must be non-empty")
    if len(cand_list) == 1 and len(ref_list) != 1:
        cand_list = cand_list * len(ref_list)  # среднее по нескольким эталонам
    elif len(ref_list) == 1 and len(cand_list) != 1:
        raise ValueError(
            f"cannot pair {len(cand_list)} candidates with a single reference; "
            "pass one candidate or one reference per element"
        )
    elif len(cand_list) != len(ref_list):
        raise ValueError(
            f"length mismatch: {len(cand_list)} candidates vs {len(ref_list)} references"
        )
    return cand_list, ref_list


# -- per-metric scoring --


def _rouge_values(
    pairs: Sequence[tuple[str, str]], lang: str, cache: Path | None
) -> dict[str, list[float]]:
    scorer = _get_rouge_scorer(lang)
    values: dict[str, list[float]] = {name: [] for name in _ROUGE_KEYS}
    for candidate, reference in pairs:
        cand_norm = preprocess_for_rouge(candidate, lang)
        ref_norm = preprocess_for_rouge(reference, lang)
        miss_keys = []
        for name, rouge_key in _ROUGE_KEYS.items():
            key = _cache_key(f"rouge:{rouge_key}", _ROUGE_IMPLEMENTATION, cand_norm, ref_norm)
            cached = _cache_get(cache, key)
            if cached is not None:
                values[name].append(cached)
            else:
                values[name].append(float("nan"))
                miss_keys.append((name, rouge_key))
        if miss_keys:
            scores = scorer.score(cand_norm, ref_norm)
            for name, rouge_key in miss_keys:
                value = float(scores[rouge_key].fmeasure)
                values[name][-1] = value
                _cache_put(
                    cache,
                    _cache_key(f"rouge:{rouge_key}", _ROUGE_IMPLEMENTATION, cand_norm, ref_norm),
                    value,
                )
    return values


def _needs_chunks(tokenizer: Any, candidate: str, reference: str) -> bool:
    cand_len = safe_token_count(tokenizer, candidate)
    ref_len = safe_token_count(tokenizer, reference)
    return max(cand_len, ref_len) > CHUNK


def _bertscore_values(
    pairs: Sequence[tuple[str, str]],
    berts_config: BertsConfig,
    lang: str,
    cache: Path | None,
    windowed: bool = True,
) -> list[float]:
    scorer = _get_bert_scorer(berts_config, lang)
    tokenizer = getattr(scorer, "_tokenizer", None) if windowed else None
    config_hash = berts_config_hash(berts_config, lang)
    values: list[float] = []
    miss_indices: list[int] = []
    for index, (candidate, reference) in enumerate(pairs):
        if not candidate or not reference:
            values.append(0.0)  # вырожденные саммари дают ноль без вызова модели
            continue
        long_pair = tokenizer is not None and _needs_chunks(tokenizer, candidate, reference)
        tag = _CHUNKED_TAG if long_pair else "bertscore"
        key = _cache_key(tag, config_hash, candidate, reference)
        cached = _cache_get(cache, key)
        if cached is not None:
            values.append(cached)
        elif long_pair:
            # E3-D5: пара длиннее лимита эмбеддера → чанковый полноматричный матчинг
            raw = chunked_bertscore(candidate, reference, scorer)
            value = _apply_bert_rescale(raw, berts_config, lang, scorer)
            values.append(value)
            _cache_put(cache, key, value)
        else:
            values.append(float("nan"))
            miss_indices.append(index)
    if miss_indices:
        # Батчи по 64: гигантский батч (весь трек разом) взрывает память на
        # CPU-скоринге длинных треков (E8: mts_dialog/meddialog падали в OOM
        # на этапе метрик при batch_size == числу пар).
        batch_size = 64
        for start in range(0, len(miss_indices), batch_size):
            window_indices = miss_indices[start : start + batch_size]
            _, _, f1 = scorer.score(
                [pairs[index][0] for index in window_indices],
                [pairs[index][1] for index in window_indices],
                verbose=False,
                batch_size=len(window_indices),
            )
            for position, index in enumerate(window_indices):
                value = _apply_bert_rescale(float(f1[position]), berts_config, lang, scorer)
                values[index] = value
                candidate, reference = pairs[index]
                _cache_put(
                    cache, _cache_key("bertscore", config_hash, candidate, reference), value
                )
    return values


# -- H9-D2: GTE path ----------------------------------------------------------


_GTE_ENCODERS: dict[tuple[Any, ...], Any] = {}
_GTE_IDF_TABLES: dict[str, dict[int, float] | None] = {}


def _load_idf_table(path: str | None) -> dict[int, float] | None:
    """idf-таблица JSON ``{id_токена: вес}`` → ``{int: float}`` (H9-D6)."""
    if path is None:
        return None
    table = _GTE_IDF_TABLES.get(path)
    if table is None:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        table = {int(key): float(value) for key, value in data.items()}
        _GTE_IDF_TABLES[path] = table
    return table


def _get_gte_encoder(berts_config: BertsConfig, lang: str) -> Any:
    """Лениво загруженный оконный энкодер (GTE или BGE-M3), кэшированный по
    (модель, ревизия, слой, точность)."""
    key = (
        berts_config.model,
        berts_config.revision,
        berts_config.num_layers,
        berts_config.precision,
    )
    encoder = _GTE_ENCODERS.get(key)
    if encoder is None:
        loader = load_gte_encoder if berts_config.encoder == "gte" else load_bge_encoder
        assert berts_config.num_layers is not None  # гарантировано resolve
        encoder = loader(
            revision=berts_config.revision or GTE_REVISION,
            layer=berts_config.num_layers,
            precision=berts_config.precision,
        )
        _GTE_ENCODERS[key] = encoder
    return encoder


def _apply_gte_rescale(f1: float, berts_config: BertsConfig, lang: str) -> float:
    """Rescale GTE-пути: только явный JSON-бейзлайн (H9-D2). Константы E4
    принадлежат старым моделям и для GTE не переносятся."""
    if not berts_config.rescale_with_baseline:
        return f1
    path = berts_config.baseline_path
    if path is None:
        raise InvalidConfigError(
            "GTE rescale requires an explicit baseline_path: "
            "the E4 constants belong to the legacy models"
        )
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    baseline = float(data["mean"])
    return (f1 - baseline) / (1 - baseline)


def _gte_bertscore_values(
    pairs: Sequence[tuple[str, str]],
    berts_config: BertsConfig,
    lang: str,
    cache: Path | None,
    windowed: bool,
) -> list[float]:
    """Оценки GTE BERTScore (H9-D2): один проход для вмещающейся стороны,
    окна E3 для переполнения, никогда без молчаливого усечения."""
    encoder = _get_gte_encoder(berts_config, lang)
    limit = berts_config.max_tokens if berts_config.max_tokens is not None else GTE_LIMIT
    identity = _gte_config_hash(berts_config, lang)
    values: list[float] = []
    for candidate, reference in pairs:
        if not candidate or not reference:
            values.append(0.0)
            continue
        cand_len = safe_token_count(encoder.tokenizer, candidate)
        ref_len = safe_token_count(encoder.tokenizer, reference)
        if max(cand_len, ref_len) > limit and not windowed:
            raise InvalidConfigError(
                f"GTE BERTScore: pair lengths ({cand_len}, {ref_len}) including "
                f"special tokens exceed the encoder limit {limit}; "
                "pass windowed=True to score with explicit windows"
            )
        key = _cache_key(_GTE_IMPLEMENTATION, identity, candidate, reference)
        cached = _cache_get(cache, key)
        if cached is not None:
            values.append(cached)
            continue
        _, _, raw_f1 = windowed_gte_match(
            candidate,
            reference,
            encoder,
            limit=limit,
            overlap=berts_config.overlap,
            idf=_load_idf_table(berts_config.idf_table),
        )
        value = _apply_gte_rescale(raw_f1, berts_config, lang)
        values.append(value)
        _cache_put(cache, key, value)
    return values


# -- public entry point --


def compute_metrics(
    candidates: str | Sequence[str],
    references: str | Sequence[str],
    lang: str,
    metrics: str | Sequence[str] = ("rouge-1", "rouge-2", "rouge-l", "bertscore"),
    *,
    berts_config: BertsConfig | None = None,
    per_pair: bool = False,
    cache_dir: str | os.PathLike[str] | None = None,
    windowed: bool = True,
) -> dict[str, float | list[float]]:
    """Вычислить метрики саммаризации для пар (кандидат, эталон) (E2).

    Returns means over the pairs (or per-pair lists with ``per_pair=True``).
    ``lang``: ru / en / auto (auto определяется по доле кириллицы, как в
    подсистеме скоринга). ``berts_config=None`` берёт таблицу 9; смена модели,
    слоя или бейзлайна меняет хеш конфигурации и инвалидирует кэш скоров.
    """
    if lang not in _LANGUAGES:
        raise InvalidConfigError(f"lang: {lang!r}; expected ru, en or auto")
    metric_names = (metrics,) if isinstance(metrics, str) else tuple(metrics)
    unknown = [name for name in metric_names if name not in _METRICS]
    if unknown:
        raise InvalidConfigError(f"metrics: unknown {unknown}; expected subset of {_METRICS}")
    if not metric_names:
        return {}

    cand_texts, ref_texts = _normalize_pairs(candidates, references)
    resolved_lang = detect_language(cand_texts[0]) if lang == "auto" else lang
    cache = _eval_cache_dir(cache_dir)

    values: dict[str, list[float]] = {}
    rouge_names = [name for name in metric_names if name in _ROUGE_KEYS]
    if rouge_names:
        pairs = list(zip(cand_texts, ref_texts, strict=False))
        rouge_values = _rouge_values(pairs, resolved_lang, cache)
        for name in rouge_names:
            values[name] = rouge_values[name]
    if "bertscore" in metric_names:
        resolved_berts = resolve_berts_config(berts_config, resolved_lang)
        pairs = list(zip(cand_texts, ref_texts, strict=False))
        if resolved_berts.encoder in ("gte", "bge-m3"):
            values["bertscore"] = _gte_bertscore_values(
                pairs, resolved_berts, resolved_lang, cache, windowed
            )
        else:
            values["bertscore"] = _bertscore_values(
                pairs,
                resolved_berts,
                resolved_lang,
                cache,
                windowed,
            )

    result: dict[str, float | list[float]] = {}
    for name in metric_names:
        per_pair_values = values[name]
        result[name] = per_pair_values if per_pair else sum(per_pair_values) / len(per_pair_values)
    return result
