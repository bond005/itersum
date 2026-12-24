"""Нативные метрики InfiniteBench для локальной задачи longbook_sum_eng (E6).

Воспроизводит ``lm_eval/tasks/infinitebench/utils.py`` (ROUGE-Lsum F1 с
стеммингом) — задача-эталон должна считаться так же, как встроенная.
"""
from __future__ import annotations

import re
from typing import Any


def postprocess_prediction(prediction: str) -> str:
    """Очистка предсказания — как во встроенной реализации InfiniteBench."""
    prediction = prediction.strip()
    prediction = re.sub(r"[\x00-\x1f]", " ", prediction).strip()
    return prediction


def process_results_rouge(doc: dict[str, Any], results: list[str]) -> dict[str, float]:
    """ROUGE-Lsum F1 по первому эталону (нативная метрика longbook_sum_eng)."""
    prediction = postprocess_prediction(results[0])
    answers = doc.get("answer", [])
    if not answers or not prediction:
        return {"score": 0.0}
    reference = str(answers[0])
    try:
        from rouge_score import rouge_scorer

        scorer = rouge_scorer.RougeScorer(["rougeLsum"], use_stemmer=True)
        score = scorer.score(reference, prediction)
        return {"score": score["rougeLsum"].fmeasure}
    except ImportError:
        pred_tokens = set(prediction.lower().split())
        ref_tokens = set(reference.lower().split())
        if not pred_tokens or not ref_tokens:
            return {"score": 0.0}
        overlap = len(pred_tokens & ref_tokens)
        if overlap == 0:
            return {"score": 0.0}
        precision = overlap / len(pred_tokens)
        recall = overlap / len(ref_tokens)
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {"score": f1}
