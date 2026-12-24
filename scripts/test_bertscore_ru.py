"""E4: live validation of the RU BERTScore configuration (marked `model`).

Проверяет порядок identical > paraphrase > unrelated на шести фиксированных
RU-парах и сравнивает слои 20 и 23 модели ai-forever/ru-en-RoSBERTa.
Запускается вручную при первой успешной загрузке модели (§7.6).

Usage:
    python scripts/test_bertscore_ru.py [--device cuda]
"""

from __future__ import annotations

import argparse
import sys

from itersum.evaluation.baselines import check_control_ordering, consistent_ordering
from itersum.evaluation.metrics import _DEFAULT_MODEL, _load_bert_score, berts_config_hash

RU_MODEL, RU_LAYER = _DEFAULT_MODEL["ru"]

CONTROL_PAIRS: list[tuple[str, str]] = [
    # identical
    ("Мама мыла раму.", "Мама мыла раму."),
    ("Кот спит на диване.", "Кот спит на диване."),
    # paraphrases
    ("Цена нефти выросла на два процента.", "Стоимость нефти увеличилась на 2%."),
    (
        "Он опоздал на работу из-за пробок.",
        "Из-за заторов на дорогах он пришёл на работу позже.",
    ),
    # unrelated
    ("Мама мыла раму.", "Квантовая запутанность описывает корреляции частиц."),
    ("Кот спит на диване.", "Вчера прошёл сильный дождь."),
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default=None, help="torch device (cpu/cuda)")
    args = parser.parse_args()
    module = _load_bert_score()
    candidates = [candidate for candidate, _ in CONTROL_PAIRS]
    references = [reference for _, reference in CONTROL_PAIRS]
    layer_means: dict[int, tuple[float, float, float]] = {}
    for num_layers in (RU_LAYER, 23):
        scorer = module.BERTScorer(
            model_type=RU_MODEL, num_layers=num_layers, lang="ru", device=args.device
        )
        _, _, f1 = scorer.score(
            candidates, references, verbose=False, batch_size=len(CONTROL_PAIRS)
        )
        scores = [float(value) for value in f1]
        ok, mean_identical, mean_paraphrase, mean_unrelated = check_control_ordering(
            scores[0:2], scores[2:4], scores[4:6]
        )
        layer_means[num_layers] = (mean_identical, mean_paraphrase, mean_unrelated)
        print(
            f"layer {num_layers}: identical={mean_identical:.4f} "
            f"paraphrase={mean_paraphrase:.4f} unrelated={mean_unrelated:.4f} "
            f"ordering={'OK' if ok else 'FAIL'}"
        )
    passed = consistent_ordering(layer_means[RU_LAYER], layer_means[23])
    print(f"config_hash={berts_config_hash(None, 'ru')}")
    print(f"layers {RU_LAYER}/23 agree on the ordering: {'yes' if passed else 'no'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
