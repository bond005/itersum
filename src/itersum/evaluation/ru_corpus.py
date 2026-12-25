"""E7: Russian evaluation corpus manifest (spec v1.4 §9.1, table 12).

Манифест фиксирует выборку Gazeta (50 статей, ревизия, ID) и 20 юридических
документов из официальных публичных источников с происхождением, правами и
разметкой (два аннотатора + арбитр). Загрузчик валидирует полноту, уникальность
ID и диапазон токенов юридических документов.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from itersum.evaluation.metrics import compute_metrics
from itersum.exceptions import InvalidConfigError
from itersum.infra.tokens import TokenCounter

GAZETA_SAMPLE_SIZE = 50
GAZETA_MIN_TOKENS = 8_000
LEGAL_MIN_TOKENS = 20_000
LEGAL_MAX_TOKENS = 80_000
FICTION_MIN_TOKENS = 20_000


@dataclass(frozen=True)
class LegalDocument:
    """Один юридический документ корпуса с разметкой и правами (E7)."""

    id: str
    path: str
    reference_path: str
    source_url: str
    retrieved: str
    kind: str
    rights_note: str
    annotation_ids: tuple[str, ...]
    adjudicator: str


@dataclass(frozen=True)
class FictionDocument:
    """Одно художественное произведение с сюжетным эталоном (E7-D3).

    Текст — Викитека (общественное достояние); эталон — раздел «Сюжет»
    статьи RU-Википедии (CC BY-SA). Без человеческой разметки: трек
    task-focused (сюжетный пересказ).
    """

    id: str
    path: str
    reference_path: str
    source_url: str
    reference_url: str
    retrieved: str
    kind: str
    rights_note: str


@dataclass(frozen=True)
class RuCorpusManifest:
    """Манифест RU-корпуса: выборка Gazeta и юридические документы (E7)."""

    gazeta_revision: str | None
    gazeta_ids: tuple[str, ...]
    legal: tuple[LegalDocument, ...]


@dataclass(frozen=True)
class FictionManifest:
    """Манифест художественного подкорпуса (E7-D3)."""

    documents: tuple[FictionDocument, ...]


def load_fiction_manifest(
    path: str | os.PathLike[str], counter: TokenCounter | None = None
) -> FictionManifest:
    """Прочитать и провалидировать манифест художественного корпуса (E7-D3).

    Проверки: непустой список, уникальность ID, провенанс (URL источника,
    URL эталона, дата, примечание о правах); при переданном счётчике —
    нижняя граница токенов ``FICTION_MIN_TOKENS`` (верхней нет: романы
    заведомо длиннее юридического тира).
    """
    manifest_path = Path(path)
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise
    except (OSError, ValueError) as exc:
        raise ValueError(f"corrupt fiction manifest {manifest_path}: {exc}") from exc

    documents: list[FictionDocument] = []
    for item in data.get("documents", []):
        missing = [
            field
            for field in ("id", "path", "reference_path", "source_url", "reference_url")
            if not item.get(field)
        ]
        if missing:
            raise InvalidConfigError(f"fiction manifest: document missing {missing}")
        documents.append(
            FictionDocument(
                id=str(item["id"]),
                path=str(item["path"]),
                reference_path=str(item["reference_path"]),
                source_url=str(item["source_url"]),
                reference_url=str(item["reference_url"]),
                retrieved=str(item.get("retrieved", "")),
                kind=str(item.get("kind", "")),
                rights_note=str(item.get("rights_note", "")),
            )
        )
    if not documents:
        raise InvalidConfigError("fiction manifest: documents must not be empty")
    if len({document.id for document in documents}) != len(documents):
        raise InvalidConfigError("fiction manifest: duplicate document ids")
    if counter is not None:
        for document in documents:
            tokens = counter.count(Path(document.path).read_text(encoding="utf-8"))
            if tokens < FICTION_MIN_TOKENS:
                raise InvalidConfigError(
                    f"fiction manifest: document {document.id} has {tokens} tokens; "
                    f"expected at least {FICTION_MIN_TOKENS}"
                )
    return FictionManifest(documents=tuple(documents))





def load_ru_manifest(
    path: str | os.PathLike[str], counter: TokenCounter | None = None
) -> RuCorpusManifest:
    """Прочитать и провалидировать манифест RU-корпуса (E7-D).

    Проверки: уникальность ID, размер выборки Gazeta, по два аннотатора и
    арбитр на документ, происхождение с URL и примечанием о правах; при
    переданном счётчике — токенный диапазон юридических документов.
    """
    manifest_path = Path(path)
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise
    except (OSError, ValueError) as exc:
        raise ValueError(f"corrupt RU corpus manifest {manifest_path}: {exc}") from exc

    gazeta_ids = tuple(str(item) for item in data.get("gazeta_ids", []))
    if len(gazeta_ids) != GAZETA_SAMPLE_SIZE or len(set(gazeta_ids)) != GAZETA_SAMPLE_SIZE:
        raise InvalidConfigError(
            f"RU manifest: gazeta_ids must contain {GAZETA_SAMPLE_SIZE} unique ids"
        )
    gazeta_revision = data.get("gazeta_revision")
    if gazeta_revision is None:
        raise InvalidConfigError("RU manifest: gazeta_revision is not pinned")

    legal: list[LegalDocument] = []
    for item in data.get("legal", []):
        annotations = tuple(str(entry) for entry in item.get("annotation_ids", []))
        adjudicator = str(item.get("adjudicator", ""))
        if len(annotations) != 2 or not adjudicator:
            raise InvalidConfigError(
                f"RU manifest: document {item.get('id')!r} needs exactly two "
                "annotation ids and an adjudicator"
            )
        legal.append(
            LegalDocument(
                id=str(item["id"]),
                path=str(item["path"]),
                reference_path=str(item["reference_path"]),
                source_url=str(item["source_url"]),
                retrieved=str(item["retrieved"]),
                kind=str(item["kind"]),
                rights_note=str(item["rights_note"]),
                annotation_ids=annotations,
                adjudicator=adjudicator,
            )
        )
    if len(legal) != 20:
        raise InvalidConfigError(f"RU manifest: expected 20 legal documents, got {len(legal)}")
    if len({document.id for document in legal}) != len(legal):
        raise InvalidConfigError("RU manifest: duplicate legal document ids")
    for document in legal:
        if not document.source_url or not document.rights_note:
            raise InvalidConfigError(
                f"RU manifest: document {document.id} needs a source_url and a rights_note"
            )
    if counter is not None:
        for document in legal:
            tokens = counter.count(Path(document.path).read_text(encoding="utf-8"))
            if not LEGAL_MIN_TOKENS <= tokens <= LEGAL_MAX_TOKENS:
                raise InvalidConfigError(
                    f"RU manifest: document {document.id} has {tokens} tokens; "
                    f"expected [{LEGAL_MIN_TOKENS}, {LEGAL_MAX_TOKENS}]"
                )
    return RuCorpusManifest(
        gazeta_revision=gazeta_revision, gazeta_ids=gazeta_ids, legal=tuple(legal)
    )


_SELFCHECK_PAIR = ("Мама мыла раму.", "мама мыла раму!!!")


def rouge_nonempty_selfcheck(
    lang: str = "ru", cache_dir: str | os.PathLike[str] | None = None
) -> float:
    """Самотест непустых совпадений ROUGE (E7-D5).

    Идентичная пара, различающаяся регистром и пунктуацией, обязана дать
    rouge-1 F1 = 1.0 после кириллической предобработки; меньшие значения
    означают, что предобработка не работает и прогон не имеет смысла.
    """
    result = compute_metrics(
        _SELFCHECK_PAIR[0], _SELFCHECK_PAIR[1], lang, ("rouge-1",), cache_dir=cache_dir
    )
    return cast(float, result["rouge-1"])
