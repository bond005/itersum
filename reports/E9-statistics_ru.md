# E9: статистика оценки — контрольные запуски, 30–31 декабря 2026 г.

[English](E9-statistics.md) · [Пороги](thresholds/E9-thresholds_ru.md) · [Протокол](../specifications/E9-thresholds_ru.md)

## EN

- Запуски: cnn_dailymail, longbench_gov_report, longbench_multi_news, longbench_qmsum, longbook_sum_eng (acceptance)
- Выборка: запланировано 203, успешно 203, основная выборка (R > 1): 112
- Бутстрэп: seed 20261230, 10000 replicates, CI 95%

Парные показатели по метрикам (основная выборка)

| metric | n | mean ours | mean baseline | mean Δ | median Δ | std | wins | ties | losses | CI95 low | CI95 high |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bertscore | 112 | 0.7481 | 0.7395 | 0.0086 | 0.0101 | 0.0195 | 79 | 0 | 33 | 0.0048 | 0.0122 |
| rouge-1 | 112 | 0.3055 | 0.2305 | 0.0750 | 0.0704 | 0.0855 | 92 | 0 | 20 | 0.0587 | 0.0906 |
| rouge-2 | 112 | 0.0689 | 0.0497 | 0.0192 | 0.0167 | 0.0300 | 92 | 0 | 20 | 0.0133 | 0.0246 |
| rouge-l | 112 | 0.1457 | 0.1212 | 0.0245 | 0.0230 | 0.0340 | 90 | 0 | 22 | 0.0180 | 0.0307 |

ID по категориям длины

- extremely-long: 18
- moderately-long: 9
- short: 91
- very-long: 85

Суммарные счётчики

| method | requests | input | output | cache | accepted | rejected |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 202 | 2097543 | 50096 | 1 | 203 | 0 |
| itersum | 1589 | 21021367 | 429903 | 103 | 1692 | 0 |

Доля выбраковки (itersum, все уровни): 0.0000% (0 / 1692)

## RU

- Запуски: ru-fiction, ru-legal-gazeta (acceptance)
- Выборка: запланировано 100, успешно 100, основная выборка (R > 1): 49
- Бутстрэп: seed 20261230, 10000 replicates, CI 95%

Парные показатели по метрикам (основная выборка)

| metric | n | mean ours | mean baseline | mean Δ | median Δ | std | wins | ties | losses | CI95 low | CI95 high |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bertscore | 49 | 0.7317 | 0.7237 | 0.0080 | 0.0037 | 0.0256 | 30 | 0 | 19 | 0.0010 | 0.0152 |
| rouge-1 | 49 | 0.2979 | 0.2520 | 0.0459 | 0.0636 | 0.0735 | 38 | 0 | 11 | 0.0249 | 0.0664 |
| rouge-2 | 49 | 0.0619 | 0.0568 | 0.0051 | 0.0096 | 0.0276 | 36 | 0 | 13 | -0.0027 | 0.0125 |
| rouge-l | 49 | 0.1377 | 0.1289 | 0.0087 | 0.0126 | 0.0322 | 33 | 0 | 16 | -0.0005 | 0.0176 |

ID по категориям длины

- extremely-long: 10
- long: 11
- moderately-long: 6
- short: 51
- very-long: 22

Суммарные счётчики

| method | requests | input | output | cache | accepted | rejected |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 89 | 884483 | 28927 | 11 | 100 | 0 |
| itersum | 375 | 8392657 | 209232 | 349 | 724 | 0 |

Доля выбраковки (itersum, все уровни): 0.0000% (0 / 724)

