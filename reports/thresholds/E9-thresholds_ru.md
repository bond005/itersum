# E9: пороги приёмки §9.2 — контрольная оценка, 30–31 декабря 2026 г.

[English](E9-thresholds.md) · [Протокол](../../specifications/E9-thresholds_ru.md) · [Статистика](../E9-statistics_ru.md) · [Готовность](../E-stage_ru.md)

Запуски: EN `full-en-cnn_dailymail`, `full-en-longbench_gov_report`, `full-en-longbench_multi_news`, `full-en-longbench_qmsum`, `full-en-longbook_sum_eng`; RU `full-ru-ru-rest`, `full-ru-ru-fiction`; медицинский `mimic_repsum_local` (500 примеров) с отдельным F1-RadGraph в med-env. Выборка: документы с R > 1 определялись до генерации; 203 EN и 100 RU ID, все успешны.

| проверка | статус | измерено | порог |
|---|---|---|---|
| ru.rouge-2 | NOT-RUN | - | ориентир ≥ 0,12 |
| en.rouge-2 | INFO | 0,1472 | ориентир ≥ 0,15 (GovReport) |
| ru.bertscore-delta | FAIL | 0,0080 | ≥ бейзлайн + 0,01 |
| en.bertscore-delta | FAIL | 0,0086 | ≥ бейзлайн + 0,01 |
| rejection | PASS | 0,0000 | ≤ 0,05 |
| radgraph | PASS | 0,0803 | ≥ бейзлайн |

Примечания. RU ROUGE-2 — NOT-RUN: в RU-треке нет задачи GovReport (E9-D1; по E9-D2 строка информационная). Дельты BERTScore посчитаны дефолтами E2 (`FacebookAI/roberta-large-mnli` L19 для EN, `ai-forever/ru-en-RoSBERTa` L20 для RU), исходная F1, чанковое сопоставление (E3-D5), без нормировки. Обе дельты положительны, их интервалы включают порог +0,01 (EN [+0,0048; +0,0122], RU [+0,0010; +0,0152]), но средние ниже критерия. Все 500 примеров MIMIC помещаются в окно (максимальный R 0,196), ветки побайтово одинаковы, общий F1-RadGraph 0,0803 — в диапазоне опубликованной таблицы 19 (0,059–0,093).
