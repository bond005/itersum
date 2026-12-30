"""E8-D2: локальная реплика задачи `mimic_repsum` без radgraph в импортах.

Закреплённая задача lm-eval грузит `radgraph` на уровне модуля; radgraph 0.1.18
несовместим с transformers 5.x основного окружения (см. reports/E8-medical.md
§4). Локальная задача повторяет извлечение входа и эталона закреплённой
задачи, считает штатные метрики BLEU/ROUGE/BLEURT/BERTScore лениво через
`evaluate`, а F1-RadGraph исключён из harness-прогона и вычисляется отдельно
скриптом `scripts/score_radgraph.py` в окружении med-env (transformers 4.49).
Отклонение записано в E8-D2.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def _split_sections(text: str) -> tuple[str, str]:
    """Найти IMPRESSION и FINDING; вернуть (impressions, findings) как в
    закреплённой задаче: части до первого таба «     »."""
    impression_at = text.find("IMPRESSION")
    finding_at = text.find("FINDING")
    if impression_at == -1:
        impression_at = len(text)
    if finding_at == -1:
        finding_at = len(text)
    if impression_at < finding_at:
        impressions = text[impression_at:finding_at].split("     ")[0]
        findings = text[finding_at:].split("     ")[0]
    else:
        impressions = text[impression_at:].split("     ")[0]
        findings = text[finding_at:impression_at].split("     ")[0]
    return impressions, findings


def mimic_doc_to_text(doc: Mapping[str, Any]) -> str:
    """Вход генерации — как в закреплённой задаче (E8-D2)."""
    text = str(doc["extractive_notes_summ"])
    impressions, findings = _split_sections(text)
    if len(findings) < 5 < len(impressions):
        findings = text[: text.find("IMPRESSION")]
    return f"Given the findings: {findings}.\nSummarize the findings."


def mimic_doc_to_target(doc: Mapping[str, Any]) -> str:
    """Эталон — секция IMPRESSION (E8-D2)."""
    return _split_sections(str(doc["extractive_notes_summ"]))[0]


def _metric_scores(pred: list[str], refs: list[str]) -> dict[str, float]:
    """Штатные метрики закреплённой задачи через evaluate (лениво)."""
    import evaluate  # type: ignore[import-untyped]
    import numpy as np  # локально: метрическая фаза не трогает офлайн-тесты

    bleu = evaluate.load("bleu")
    rouge = evaluate.load("rouge")
    bleurt = evaluate.load("bleurt", "bleurt-base-512", module_type="metric")
    bertscore = evaluate.load("bertscore")
    results: dict[str, float] = {}
    try:
        results["bleu"] = float(bleu.compute(predictions=pred, references=refs)["bleu"])
    except Exception:  # noqa: BLE001 - как в закреплённой задаче
        results["bleu"] = np.nan
    try:
        rouge_results = rouge.compute(predictions=pred, references=refs)
        results["rouge1"] = float(rouge_results["rouge1"])
        results["rouge2"] = float(rouge_results["rouge2"])
        results["rougeL"] = float(rouge_results["rougeL"])
    except Exception:  # noqa: BLE001
        results["rouge1"] = np.nan
        results["rouge2"] = np.nan
        results["rougeL"] = np.nan
    try:
        scores = bleurt.compute(predictions=pred, references=refs)["scores"]
        results["bleurt"] = float(np.mean(scores))
    except Exception:  # noqa: BLE001
        results["bleurt"] = np.nan
    try:
        scores = bertscore.compute(predictions=pred, references=refs, lang="en")["f1"]
        results["bert_score"] = float(np.mean(scores))
    except Exception:  # noqa: BLE001
        results["bert_score"] = np.nan
    if results.get("bleu") == 0:
        results["bleu"] += 1e-5  # как в закреплённой задаче (stderr)
    return results


def mimic_process_results(doc: Mapping[str, Any], results: list[str]) -> dict[str, float]:
    """Штатные метрики без F1-RadGraph (E8-D2); короткие пары — NaN."""
    import numpy as np

    pred = [str(results[0])]
    refs = [mimic_doc_to_target(doc)]
    if len(refs[0]) < 5 or len(pred[0]) < 5:
        return {
            "bleu": np.nan,
            "rouge1": np.nan,
            "rouge2": np.nan,
            "rougeL": np.nan,
            "bleurt": np.nan,
            "bert_score": np.nan,
        }
    return _metric_scores(pred, refs)
