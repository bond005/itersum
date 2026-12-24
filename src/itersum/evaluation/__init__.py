"""Offline evaluation toolkit (spec v1.4 §7.6): ROUGE, BERTScore, thresholds.

Nothing in this package is imported by the runtime library. Heavy dependencies
(``bert_score``, ``rouge_score``, ``lm_eval``) load lazily through the
``itersum[eval]`` extra, so the base install stays light.
"""

from pathlib import Path

from itersum.evaluation.metrics import (
    BertsConfig,
    berts_config_hash,
    compute_metrics,
    preprocess_for_rouge,
    resolve_berts_config,
)
from itersum.evaluation.windows import windowed_bertscore

# Директория include-пака YAML для lm-eval (E5); устанавливается вместе с wheel.
TASKS_DIR = Path(__file__).with_name("tasks")

__all__ = [
    "BertsConfig",
    "TASKS_DIR",
    "berts_config_hash",
    "compute_metrics",
    "preprocess_for_rouge",
    "resolve_berts_config",
    "windowed_bertscore",
]
