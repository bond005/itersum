# E1. Парные записи (выборка EN)

[English](paired_report.md)

- Время формирования: 2026-12-29T06:51:03.889288+00:00
- Ревизия Git: 15d04f521be83af2afa0170c24d422c1acdc5a82
- Платформа: Linux-7.0.0-56-generic-x86_64-with-glibc2.39
- config: `{"max_input_tokens": 16384, "max_completion_tokens": 512, "overlap_ratio": 0.1, "max_depth": 8, "n_candidates": 1, "n_candidates_final": 1, "sampling_temperatures": [0.0], "language": "en", "grammar_model_en": "agentlans/snowflake-arctic-xs-grammar-classifier", "grammar_model_ru": "s-nlp/ruRoberta-large-RuCoLa-v1", "readability_model_en": "agentlans/deberta-v3-base-readability-v2", "weights": [0.5, 0.5], "min_compression_ratio": 0.95, "prompt_lang": "en", "trace": false, "question": "", "extra_prompts": {}, "scoring.backend": "auto", "scoring.spacy_package": "itersum_scorers", "client.base_url": "http://localhost:18207/v1", "client.model": "qwen", "client.rate_min_delay": 0.5, "client.rate_max_simultaneous": 4, "client.rate_max_per_minute": 60, "client.retry_times_sec": [2, 2, 2, 2, 2], "client.cache_dir": "/tmp/opencode/e6/llm-cache", "client.timeout_sec": 300.0, "client.reasoning_effort": null, "tokenizer.backend": "hf", "tokenizer.name": "Qwen/Qwen2.5-7B-Instruct"}`

## Записи

| ID | Метод | Длина | Запросы | Вход | Выход | Кэш | Время, с | Ошибка |
|---|---|---|---|---|---|---|---|---|
| cnn_dailymail:0 | baseline | 222 | 0 | 765 | 223 | 1 | 1.990 |  |
| cnn_dailymail:0 | itersum | 222 | 0 | 765 | 223 | 1 | 0.004 |  |
| cnn_dailymail:1 | baseline | 189 | 0 | 558 | 190 | 1 | 0.003 |  |
| cnn_dailymail:1 | itersum | 189 | 0 | 558 | 190 | 1 | 0.003 |  |
| cnn_dailymail:2 | baseline | 213 | 0 | 983 | 214 | 1 | 0.005 |  |
| cnn_dailymail:2 | itersum | 213 | 0 | 983 | 214 | 1 | 0.004 |  |
| cnn_dailymail:3 | baseline | 119 | 0 | 294 | 120 | 1 | 0.002 |  |
| cnn_dailymail:3 | itersum | 119 | 0 | 294 | 120 | 1 | 0.002 |  |
| cnn_dailymail:4 | baseline | 139 | 0 | 491 | 140 | 1 | 0.003 |  |
| cnn_dailymail:4 | itersum | 139 | 0 | 491 | 140 | 1 | 0.002 |  |
| cnn_dailymail:5 | baseline | 111 | 0 | 620 | 112 | 1 | 0.003 |  |
| cnn_dailymail:5 | itersum | 111 | 0 | 620 | 112 | 1 | 0.002 |  |
| cnn_dailymail:6 | baseline | 193 | 0 | 1076 | 194 | 1 | 0.004 |  |
| cnn_dailymail:6 | itersum | 193 | 0 | 1076 | 194 | 1 | 0.003 |  |
| cnn_dailymail:7 | baseline | 129 | 0 | 538 | 130 | 1 | 0.002 |  |
| cnn_dailymail:7 | itersum | 129 | 0 | 538 | 130 | 1 | 0.002 |  |
| cnn_dailymail:8 | baseline | 142 | 0 | 457 | 143 | 1 | 0.002 |  |
| cnn_dailymail:8 | itersum | 142 | 0 | 457 | 143 | 1 | 0.002 |  |
| cnn_dailymail:9 | baseline | 76 | 0 | 203 | 77 | 1 | 0.001 |  |
| cnn_dailymail:9 | itersum | 76 | 0 | 203 | 77 | 1 | 0.001 |  |
| cnn_dailymail:10 | baseline | 90 | 0 | 196 | 91 | 1 | 0.001 |  |
| cnn_dailymail:10 | itersum | 90 | 0 | 196 | 91 | 1 | 0.001 |  |
| cnn_dailymail:11 | baseline | 168 | 0 | 682 | 169 | 1 | 0.003 |  |
| cnn_dailymail:11 | itersum | 168 | 0 | 682 | 169 | 1 | 0.002 |  |
| cnn_dailymail:12 | baseline | 172 | 0 | 665 | 173 | 1 | 0.003 |  |
| cnn_dailymail:12 | itersum | 172 | 0 | 665 | 173 | 1 | 0.002 |  |
| cnn_dailymail:13 | baseline | 159 | 0 | 1250 | 160 | 1 | 0.004 |  |
| cnn_dailymail:13 | itersum | 159 | 0 | 1250 | 160 | 1 | 0.004 |  |
| cnn_dailymail:14 | baseline | 153 | 0 | 416 | 154 | 1 | 0.002 |  |
| cnn_dailymail:14 | itersum | 153 | 0 | 416 | 154 | 1 | 0.002 |  |
| cnn_dailymail:15 | baseline | 172 | 0 | 1337 | 173 | 1 | 0.005 |  |
| cnn_dailymail:15 | itersum | 172 | 0 | 1337 | 173 | 1 | 0.004 |  |
| cnn_dailymail:16 | baseline | 144 | 0 | 953 | 145 | 1 | 0.003 |  |
| cnn_dailymail:16 | itersum | 144 | 0 | 953 | 145 | 1 | 0.003 |  |
| cnn_dailymail:17 | baseline | 129 | 0 | 1521 | 130 | 1 | 0.005 |  |
| cnn_dailymail:17 | itersum | 129 | 0 | 1521 | 130 | 1 | 0.004 |  |
| cnn_dailymail:18 | baseline | 148 | 0 | 1194 | 149 | 1 | 0.004 |  |
| cnn_dailymail:18 | itersum | 148 | 0 | 1194 | 149 | 1 | 0.003 |  |
| cnn_dailymail:19 | baseline | 134 | 0 | 564 | 135 | 1 | 0.002 |  |
| cnn_dailymail:19 | itersum | 134 | 0 | 564 | 135 | 1 | 0.002 |  |
| cnn_dailymail:20 | baseline | 167 | 0 | 1220 | 168 | 1 | 0.004 |  |
| cnn_dailymail:20 | itersum | 167 | 0 | 1220 | 168 | 1 | 0.004 |  |
| cnn_dailymail:21 | baseline | 214 | 0 | 1023 | 216 | 1 | 0.004 |  |
| cnn_dailymail:21 | itersum | 214 | 0 | 1023 | 216 | 1 | 0.003 |  |
| cnn_dailymail:22 | baseline | 171 | 0 | 1265 | 172 | 1 | 0.004 |  |
| cnn_dailymail:22 | itersum | 171 | 0 | 1265 | 172 | 1 | 0.004 |  |
| cnn_dailymail:23 | baseline | 160 | 0 | 504 | 161 | 1 | 0.002 |  |
| cnn_dailymail:23 | itersum | 160 | 0 | 504 | 161 | 1 | 0.002 |  |
| cnn_dailymail:24 | baseline | 169 | 0 | 552 | 170 | 1 | 0.002 |  |
| cnn_dailymail:24 | itersum | 169 | 0 | 552 | 170 | 1 | 0.002 |  |
| cnn_dailymail:25 | baseline | 268 | 0 | 1329 | 269 | 1 | 0.005 |  |
| cnn_dailymail:25 | itersum | 268 | 0 | 1329 | 269 | 1 | 0.004 |  |
| cnn_dailymail:26 | baseline | 141 | 0 | 413 | 142 | 1 | 0.002 |  |
| cnn_dailymail:26 | itersum | 141 | 0 | 413 | 142 | 1 | 0.002 |  |
| cnn_dailymail:27 | baseline | 174 | 0 | 603 | 175 | 1 | 0.002 |  |
| cnn_dailymail:27 | itersum | 174 | 0 | 603 | 175 | 1 | 0.002 |  |
| cnn_dailymail:28 | baseline | 195 | 0 | 829 | 196 | 1 | 0.003 |  |
| cnn_dailymail:28 | itersum | 195 | 0 | 829 | 196 | 1 | 0.003 |  |
| cnn_dailymail:29 | baseline | 166 | 0 | 843 | 167 | 1 | 0.003 |  |
| cnn_dailymail:29 | itersum | 166 | 0 | 843 | 167 | 1 | 0.003 |  |
| cnn_dailymail:30 | baseline | 213 | 0 | 527 | 214 | 1 | 0.002 |  |
| cnn_dailymail:30 | itersum | 213 | 0 | 527 | 214 | 1 | 0.002 |  |
| cnn_dailymail:31 | baseline | 335 | 0 | 1997 | 336 | 1 | 0.006 |  |
| cnn_dailymail:31 | itersum | 335 | 0 | 1997 | 336 | 1 | 0.006 |  |
| cnn_dailymail:32 | baseline | 172 | 0 | 675 | 173 | 1 | 0.003 |  |
| cnn_dailymail:32 | itersum | 172 | 0 | 675 | 173 | 1 | 0.003 |  |
| cnn_dailymail:33 | baseline | 108 | 0 | 598 | 109 | 1 | 0.002 |  |
| cnn_dailymail:33 | itersum | 108 | 0 | 598 | 109 | 1 | 0.002 |  |
| cnn_dailymail:34 | baseline | 219 | 0 | 465 | 220 | 1 | 0.002 |  |
| cnn_dailymail:34 | itersum | 219 | 0 | 465 | 220 | 1 | 0.002 |  |
| cnn_dailymail:35 | baseline | 288 | 0 | 1019 | 289 | 1 | 0.004 |  |
| cnn_dailymail:35 | itersum | 288 | 0 | 1019 | 289 | 1 | 0.004 |  |
| cnn_dailymail:36 | baseline | 207 | 0 | 1396 | 208 | 1 | 0.005 |  |
| cnn_dailymail:36 | itersum | 207 | 0 | 1396 | 208 | 1 | 0.004 |  |
| cnn_dailymail:37 | baseline | 147 | 0 | 1512 | 148 | 1 | 0.005 |  |
| cnn_dailymail:37 | itersum | 147 | 0 | 1512 | 148 | 1 | 0.004 |  |
| cnn_dailymail:38 | baseline | 152 | 0 | 737 | 153 | 1 | 0.003 |  |
| cnn_dailymail:38 | itersum | 152 | 0 | 737 | 153 | 1 | 0.003 |  |
| cnn_dailymail:39 | baseline | 226 | 0 | 2423 | 227 | 1 | 0.006 |  |
| cnn_dailymail:39 | itersum | 226 | 0 | 2423 | 227 | 1 | 0.006 |  |
| cnn_dailymail:40 | baseline | 119 | 0 | 344 | 120 | 1 | 0.002 |  |
| cnn_dailymail:40 | itersum | 119 | 0 | 344 | 120 | 1 | 0.002 |  |
| cnn_dailymail:41 | baseline | 372 | 0 | 1963 | 373 | 1 | 0.007 |  |
| cnn_dailymail:41 | itersum | 372 | 0 | 1963 | 373 | 1 | 0.006 |  |
| cnn_dailymail:42 | baseline | 164 | 0 | 432 | 165 | 1 | 0.002 |  |
| cnn_dailymail:42 | itersum | 164 | 0 | 432 | 165 | 1 | 0.002 |  |
| cnn_dailymail:43 | baseline | 153 | 0 | 504 | 154 | 1 | 0.002 |  |
| cnn_dailymail:43 | itersum | 153 | 0 | 504 | 154 | 1 | 0.002 |  |
| cnn_dailymail:44 | baseline | 211 | 0 | 961 | 212 | 1 | 0.003 |  |
| cnn_dailymail:44 | itersum | 211 | 0 | 961 | 212 | 1 | 0.003 |  |
| cnn_dailymail:45 | baseline | 93 | 0 | 312 | 94 | 1 | 0.002 |  |
| cnn_dailymail:45 | itersum | 93 | 0 | 312 | 94 | 1 | 0.001 |  |
| cnn_dailymail:46 | baseline | 100 | 0 | 411 | 101 | 1 | 0.002 |  |
| cnn_dailymail:46 | itersum | 100 | 0 | 411 | 101 | 1 | 0.002 |  |
| cnn_dailymail:47 | baseline | 130 | 0 | 1305 | 131 | 1 | 0.004 |  |
| cnn_dailymail:47 | itersum | 130 | 0 | 1305 | 131 | 1 | 0.004 |  |
| cnn_dailymail:48 | baseline | 205 | 0 | 648 | 206 | 1 | 0.003 |  |
| cnn_dailymail:48 | itersum | 205 | 0 | 648 | 206 | 1 | 0.003 |  |
| cnn_dailymail:49 | baseline | 114 | 0 | 302 | 115 | 1 | 0.002 |  |
| cnn_dailymail:49 | itersum | 114 | 0 | 302 | 115 | 1 | 0.002 |  |
| longbench_gov_report:0 | baseline | 359 | 0 | 11107 | 360 | 1 | 0.031 |  |
| longbench_gov_report:0 | itersum | 359 | 0 | 11107 | 360 | 1 | 0.025 |  |
| longbench_gov_report:1 | baseline | 507 | 1 | 15866 | 508 | 0 | 7.135 |  |
| longbench_gov_report:1 | itersum | 505 | 0 | 19383 | 1333 | 3 | 0.116 |  |
| longbench_gov_report:2 | baseline | 355 | 0 | 9842 | 356 | 1 | 0.026 |  |
| longbench_gov_report:2 | itersum | 355 | 0 | 9842 | 356 | 1 | 0.025 |  |
| longbench_gov_report:3 | baseline | 512 | 0 | 8823 | 512 | 1 | 0.024 |  |
| longbench_gov_report:3 | itersum | 512 | 0 | 8823 | 512 | 1 | 0.023 |  |
| longbench_gov_report:4 | baseline | 382 | 0 | 13010 | 383 | 1 | 0.036 |  |
| longbench_gov_report:4 | itersum | 382 | 0 | 13010 | 383 | 1 | 0.036 |  |
| longbench_gov_report:5 | baseline | 375 | 0 | 8203 | 376 | 1 | 0.024 |  |
| longbench_gov_report:5 | itersum | 375 | 0 | 8203 | 376 | 1 | 0.023 |  |
| longbench_gov_report:6 | baseline | 267 | 0 | 4331 | 268 | 1 | 0.013 |  |
| longbench_gov_report:6 | itersum | 267 | 0 | 4331 | 268 | 1 | 0.014 |  |
| longbench_gov_report:7 | baseline | 486 | 1 | 15866 | 487 | 0 | 6.859 |  |
| longbench_gov_report:7 | itersum | 315 | 0 | 18250 | 1020 | 3 | 0.123 |  |
| longbench_gov_report:8 | baseline | 429 | 0 | 4208 | 430 | 1 | 0.014 |  |
| longbench_gov_report:8 | itersum | 429 | 0 | 4208 | 430 | 1 | 0.013 |  |
| longbench_gov_report:9 | baseline | 452 | 0 | 15381 | 453 | 1 | 0.043 |  |
| longbench_gov_report:9 | itersum | 452 | 0 | 15381 | 453 | 1 | 0.043 |  |
| longbench_gov_report:10 | baseline | 447 | 1 | 15866 | 448 | 0 | 6.402 |  |
| longbench_gov_report:10 | itersum | 331 | 0 | 22089 | 1262 | 3 | 0.138 |  |
| longbench_gov_report:11 | baseline | 435 | 0 | 10734 | 436 | 1 | 0.031 |  |
| longbench_gov_report:11 | itersum | 435 | 0 | 10734 | 436 | 1 | 0.031 |  |
| longbench_gov_report:12 | baseline | 372 | 0 | 11351 | 373 | 1 | 0.031 |  |
| longbench_gov_report:12 | itersum | 372 | 0 | 11351 | 373 | 1 | 0.031 |  |
| longbench_gov_report:13 | baseline | 421 | 0 | 8919 | 422 | 1 | 0.026 |  |
| longbench_gov_report:13 | itersum | 421 | 0 | 8919 | 422 | 1 | 0.025 |  |
| longbench_gov_report:14 | baseline | 442 | 1 | 15866 | 443 | 0 | 6.362 |  |
| longbench_gov_report:14 | itersum | 512 | 0 | 21610 | 1157 | 3 | 0.155 |  |
| longbench_gov_report:15 | baseline | 423 | 0 | 7654 | 424 | 1 | 0.022 |  |
| longbench_gov_report:15 | itersum | 423 | 0 | 7654 | 424 | 1 | 0.022 |  |
| longbench_gov_report:16 | baseline | 487 | 0 | 5459 | 488 | 1 | 0.017 |  |
| longbench_gov_report:16 | itersum | 487 | 0 | 5459 | 488 | 1 | 0.017 |  |
| longbench_gov_report:17 | baseline | 327 | 0 | 10639 | 328 | 1 | 0.033 |  |
| longbench_gov_report:17 | itersum | 327 | 0 | 10639 | 328 | 1 | 0.032 |  |
| longbench_gov_report:18 | baseline | 469 | 0 | 6688 | 470 | 1 | 0.021 |  |
| longbench_gov_report:18 | itersum | 469 | 0 | 6688 | 470 | 1 | 0.020 |  |
| longbench_gov_report:19 | baseline | 351 | 0 | 4328 | 352 | 1 | 0.013 |  |
| longbench_gov_report:19 | itersum | 351 | 0 | 4328 | 352 | 1 | 0.013 |  |
| longbench_multi_news:0 | baseline | 358 | 0 | 2756 | 359 | 1 | 0.009 |  |
| longbench_multi_news:0 | itersum | 358 | 0 | 2756 | 359 | 1 | 0.009 |  |
| longbench_multi_news:1 | baseline | 423 | 0 | 1776 | 424 | 1 | 0.007 |  |
| longbench_multi_news:1 | itersum | 423 | 0 | 1776 | 424 | 1 | 0.006 |  |
| longbench_multi_news:2 | baseline | 321 | 0 | 1724 | 322 | 1 | 0.006 |  |
| longbench_multi_news:2 | itersum | 321 | 0 | 1724 | 322 | 1 | 0.006 |  |
| longbench_multi_news:3 | baseline | 362 | 0 | 1792 | 363 | 1 | 0.007 |  |
| longbench_multi_news:3 | itersum | 362 | 0 | 1792 | 363 | 1 | 0.007 |  |
| longbench_multi_news:4 | baseline | 176 | 0 | 643 | 177 | 1 | 0.003 |  |
| longbench_multi_news:4 | itersum | 176 | 0 | 643 | 177 | 1 | 0.003 |  |
| longbench_multi_news:5 | baseline | 364 | 0 | 1492 | 365 | 1 | 0.006 |  |
| longbench_multi_news:5 | itersum | 364 | 0 | 1492 | 365 | 1 | 0.006 |  |
| longbench_multi_news:6 | baseline | 403 | 0 | 2944 | 404 | 1 | 0.009 |  |
| longbench_multi_news:6 | itersum | 403 | 0 | 2944 | 404 | 1 | 0.009 |  |
| longbench_multi_news:7 | baseline | 259 | 0 | 668 | 260 | 1 | 0.003 |  |
| longbench_multi_news:7 | itersum | 259 | 0 | 668 | 260 | 1 | 0.003 |  |
| longbench_multi_news:8 | baseline | 319 | 0 | 1852 | 320 | 1 | 0.007 |  |
| longbench_multi_news:8 | itersum | 319 | 0 | 1852 | 320 | 1 | 0.007 |  |
| longbench_multi_news:9 | baseline | 387 | 0 | 1920 | 388 | 1 | 0.007 |  |
| longbench_multi_news:9 | itersum | 387 | 0 | 1920 | 388 | 1 | 0.007 |  |
| longbench_multi_news:10 | baseline | 351 | 0 | 3102 | 352 | 1 | 0.010 |  |
| longbench_multi_news:10 | itersum | 351 | 0 | 3102 | 352 | 1 | 0.009 |  |
| longbench_multi_news:11 | baseline | 307 | 0 | 1619 | 308 | 1 | 0.006 |  |
| longbench_multi_news:11 | itersum | 307 | 0 | 1619 | 308 | 1 | 0.006 |  |
| longbench_multi_news:12 | baseline | 260 | 0 | 845 | 261 | 1 | 0.004 |  |
| longbench_multi_news:12 | itersum | 260 | 0 | 845 | 261 | 1 | 0.004 |  |
| longbench_multi_news:13 | baseline | 342 | 0 | 3065 | 343 | 1 | 0.010 |  |
| longbench_multi_news:13 | itersum | 342 | 0 | 3065 | 343 | 1 | 0.010 |  |
| longbench_multi_news:14 | baseline | 417 | 0 | 1045 | 418 | 1 | 0.005 |  |
| longbench_multi_news:14 | itersum | 417 | 0 | 1045 | 418 | 1 | 0.005 |  |
| longbench_qmsum:0 | baseline | 100 | 0 | 10103 | 101 | 1 | 0.027 |  |
| longbench_qmsum:0 | itersum | 100 | 0 | 10103 | 101 | 1 | 0.027 |  |
| longbench_qmsum:1 | baseline | 65 | 0 | 10311 | 66 | 1 | 0.027 |  |
| longbench_qmsum:1 | itersum | 65 | 0 | 10311 | 66 | 1 | 0.028 |  |
| longbench_qmsum:2 | baseline | 93 | 1 | 15866 | 94 | 0 | 2.441 |  |
| longbench_qmsum:2 | itersum | 129 | 0 | 18792 | 265 | 3 | 0.128 |  |
| longbench_qmsum:3 | baseline | 64 | 0 | 15379 | 65 | 1 | 0.040 |  |
| longbench_qmsum:3 | itersum | 64 | 0 | 15379 | 65 | 1 | 0.041 |  |
| longbench_qmsum:4 | baseline | 62 | 0 | 15676 | 63 | 1 | 0.039 |  |
| longbench_qmsum:4 | itersum | 62 | 0 | 15676 | 63 | 1 | 0.040 |  |
| longbench_qmsum:5 | baseline | 65 | 0 | 6713 | 66 | 1 | 0.017 |  |
| longbench_qmsum:5 | itersum | 65 | 0 | 6713 | 66 | 1 | 0.018 |  |
| longbench_qmsum:6 | baseline | 106 | 1 | 15866 | 107 | 0 | 2.593 |  |
| longbench_qmsum:6 | itersum | 99 | 0 | 20460 | 251 | 3 | 0.152 |  |
| longbench_qmsum:7 | baseline | 149 | 1 | 15866 | 150 | 0 | 3.051 |  |
| longbench_qmsum:7 | itersum | 120 | 0 | 20310 | 278 | 3 | 0.147 |  |
| longbench_qmsum:8 | baseline | 40 | 0 | 5662 | 41 | 1 | 0.015 |  |
| longbench_qmsum:8 | itersum | 40 | 0 | 5662 | 41 | 1 | 0.015 |  |
| longbench_qmsum:9 | baseline | 36 | 0 | 11347 | 37 | 1 | 0.027 |  |
| longbench_qmsum:9 | itersum | 36 | 0 | 11347 | 37 | 1 | 0.026 |  |
| longbench_qmsum:10 | baseline | 122 | 1 | 15866 | 123 | 0 | 2.752 |  |
| longbench_qmsum:10 | itersum | 203 | 0 | 17825 | 462 | 3 | 0.124 |  |
| longbench_qmsum:11 | baseline | 63 | 0 | 10098 | 64 | 1 | 0.026 |  |
| longbench_qmsum:11 | itersum | 63 | 0 | 10098 | 64 | 1 | 0.027 |  |
| longbench_qmsum:12 | baseline | 148 | 1 | 15866 | 149 | 0 | 3.056 |  |
| longbench_qmsum:12 | itersum | 151 | 0 | 18181 | 345 | 3 | 0.122 |  |
| longbench_qmsum:13 | baseline | 64 | 0 | 15383 | 65 | 1 | 0.042 |  |
| longbench_qmsum:13 | itersum | 64 | 0 | 15383 | 65 | 1 | 0.040 |  |
| longbench_qmsum:14 | baseline | 86 | 0 | 10183 | 87 | 1 | 0.026 |  |
| longbench_qmsum:14 | itersum | 86 | 0 | 10183 | 87 | 1 | 0.026 |  |
| longbook_sum_eng:0 | baseline | 396 | 1 | 15865 | 397 | 0 | 5.841 |  |
| longbook_sum_eng:0 | itersum | 512 | 30 | 451292 | 7912 | 0 | 69.156 |  |
| longbook_sum_eng:1 | baseline | 137 | 1 | 15866 | 138 | 0 | 2.953 |  |
| longbook_sum_eng:1 | itersum | 405 | 8 | 98770 | 1701 | 0 | 18.316 |  |
| longbook_sum_eng:2 | baseline | 346 | 1 | 15865 | 347 | 0 | 5.301 |  |
| longbook_sum_eng:2 | itersum | 512 | 20 | 271828 | 5950 | 0 | 47.408 |  |
| longbook_sum_eng:3 | baseline | 314 | 1 | 15866 | 315 | 0 | 4.949 |  |
| longbook_sum_eng:3 | itersum | 512 | 9 | 103363 | 2265 | 0 | 20.011 |  |
| longbook_sum_eng:4 | baseline | 214 | 1 | 15866 | 215 | 0 | 3.816 |  |
| longbook_sum_eng:4 | itersum | 446 | 12 | 152560 | 2518 | 0 | 25.047 |  |
| longbook_sum_eng:5 | baseline | 267 | 1 | 15865 | 268 | 0 | 4.420 |  |
| longbook_sum_eng:5 | itersum | 452 | 12 | 160906 | 2684 | 0 | 27.039 |  |
| longbook_sum_eng:6 | baseline | 203 | 1 | 15866 | 204 | 0 | 3.694 |  |
| longbook_sum_eng:6 | itersum | 512 | 14 | 178522 | 4012 | 0 | 32.810 |  |
| longbook_sum_eng:7 | baseline | 164 | 1 | 15866 | 165 | 0 | 3.256 |  |
| longbook_sum_eng:7 | itersum | 491 | 9 | 107101 | 1916 | 0 | 20.055 |  |
| longbook_sum_eng:8 | baseline | 277 | 1 | 15866 | 278 | 0 | 4.540 |  |
| longbook_sum_eng:8 | itersum | 512 | 22 | 290376 | 4272 | 0 | 43.501 |  |
| longbook_sum_eng:9 | baseline | 436 | 1 | 15866 | 437 | 0 | 6.324 |  |
| longbook_sum_eng:9 | itersum | 512 | 45 | 614782 | 8567 | 0 | 84.304 |  |
| longbook_sum_eng:10 | baseline | 304 | 1 | 15866 | 305 | 0 | 4.852 |  |
| longbook_sum_eng:10 | itersum | 512 | 33 | 437851 | 6090 | 0 | 61.704 |  |
| longbook_sum_eng:11 | baseline | 148 | 1 | 15866 | 149 | 0 | 3.082 |  |
| longbook_sum_eng:11 | itersum | 512 | 9 | 102113 | 1866 | 0 | 18.600 |  |
| longbook_sum_eng:12 | baseline | 240 | 1 | 15866 | 241 | 0 | 4.115 |  |
| longbook_sum_eng:12 | itersum | 491 | 23 | 303168 | 5090 | 0 | 46.549 |  |
| longbook_sum_eng:13 | baseline | 341 | 1 | 15866 | 342 | 0 | 5.245 |  |
| longbook_sum_eng:13 | itersum | 512 | 18 | 234554 | 5357 | 0 | 42.537 |  |
| longbook_sum_eng:14 | baseline | 273 | 1 | 15866 | 274 | 0 | 4.487 |  |
| longbook_sum_eng:14 | itersum | 512 | 123 | 871606 | 28361 | 0 | 191.082 |  |
| longbook_sum_eng:15 | baseline | 267 | 1 | 15866 | 268 | 0 | 4.413 |  |
| longbook_sum_eng:15 | itersum | 512 | 50 | 693245 | 11522 | 0 | 100.757 |  |
| longbook_sum_eng:16 | baseline | 146 | 1 | 15866 | 147 | 0 | 3.053 |  |
| longbook_sum_eng:16 | itersum | 512 | 8 | 92685 | 2246 | 0 | 20.335 |  |
| longbook_sum_eng:17 | baseline | 311 | 1 | 15866 | 312 | 0 | 4.910 |  |
| longbook_sum_eng:17 | itersum | 446 | 12 | 150777 | 2588 | 0 | 25.085 |  |
| longbook_sum_eng:18 | baseline | 274 | 1 | 15866 | 275 | 0 | 4.506 |  |
| longbook_sum_eng:18 | itersum | 332 | 23 | 301807 | 5068 | 0 | 45.738 |  |
| longbook_sum_eng:19 | baseline | 272 | 1 | 15865 | 273 | 0 | 4.468 |  |
| longbook_sum_eng:19 | itersum | 512 | 31 | 459235 | 7000 | 0 | 67.333 |  |
| longbook_sum_eng:20 | baseline | 166 | 1 | 15866 | 167 | 0 | 3.285 |  |
| longbook_sum_eng:20 | itersum | 512 | 9 | 105698 | 3373 | 0 | 24.580 |  |
| longbook_sum_eng:21 | baseline | 144 | 1 | 15866 | 145 | 0 | 3.036 |  |
| longbook_sum_eng:21 | itersum | 454 | 13 | 164452 | 3207 | 0 | 27.814 |  |
| longbook_sum_eng:22 | baseline | 139 | 1 | 15865 | 140 | 0 | 2.972 |  |
| longbook_sum_eng:22 | itersum | 373 | 17 | 241435 | 4164 | 0 | 38.036 |  |
| longbook_sum_eng:23 | baseline | 237 | 1 | 15866 | 238 | 0 | 4.095 |  |
| longbook_sum_eng:23 | itersum | 512 | 11 | 139109 | 3176 | 0 | 28.204 |  |
| longbook_sum_eng:24 | baseline | 512 | 1 | 15866 | 512 | 0 | 7.172 |  |
| longbook_sum_eng:24 | itersum | 512 | 16 | 205833 | 5594 | 0 | 40.735 |  |
| longbook_sum_eng:25 | baseline | 405 | 1 | 15865 | 406 | 0 | 6.000 |  |
| longbook_sum_eng:25 | itersum | 512 | 15 | 206214 | 2875 | 0 | 31.114 |  |
| longbook_sum_eng:26 | baseline | 341 | 1 | 15865 | 342 | 0 | 5.253 |  |
| longbook_sum_eng:26 | itersum | 512 | 16 | 221799 | 5293 | 0 | 40.676 |  |
| longbook_sum_eng:27 | baseline | 176 | 1 | 15865 | 177 | 0 | 3.398 |  |
| longbook_sum_eng:27 | itersum | 512 | 17 | 250680 | 3600 | 0 | 38.038 |  |
| longbook_sum_eng:28 | baseline | 197 | 1 | 15865 | 198 | 0 | 3.627 |  |
| longbook_sum_eng:28 | itersum | 512 | 21 | 301622 | 5414 | 0 | 49.018 |  |
| longbook_sum_eng:29 | baseline | 177 | 1 | 15865 | 178 | 0 | 3.404 |  |
| longbook_sum_eng:29 | itersum | 512 | 7 | 81779 | 1663 | 0 | 17.149 |  |
| longbook_sum_eng:30 | baseline | 163 | 1 | 15865 | 164 | 0 | 3.253 |  |
| longbook_sum_eng:30 | itersum | 414 | 12 | 166134 | 2716 | 0 | 27.486 |  |
| longbook_sum_eng:31 | baseline | 473 | 1 | 15866 | 474 | 0 | 6.731 |  |
| longbook_sum_eng:31 | itersum | 460 | 8 | 105816 | 2432 | 0 | 21.281 |  |
| longbook_sum_eng:32 | baseline | 144 | 1 | 15866 | 145 | 0 | 3.029 |  |
| longbook_sum_eng:32 | itersum | 512 | 17 | 240921 | 4567 | 0 | 41.759 |  |
| longbook_sum_eng:33 | baseline | 366 | 1 | 15865 | 367 | 0 | 5.529 |  |
| longbook_sum_eng:33 | itersum | 402 | 10 | 132697 | 2145 | 0 | 21.803 |  |
| longbook_sum_eng:34 | baseline | 156 | 1 | 15866 | 157 | 0 | 3.166 |  |
| longbook_sum_eng:34 | itersum | 412 | 10 | 140891 | 2290 | 0 | 23.420 |  |
| longbook_sum_eng:35 | baseline | 308 | 1 | 15866 | 309 | 0 | 4.877 |  |
| longbook_sum_eng:35 | itersum | 507 | 29 | 434935 | 9085 | 0 | 71.758 |  |
| longbook_sum_eng:36 | baseline | 414 | 1 | 15866 | 415 | 0 | 6.093 |  |
| longbook_sum_eng:36 | itersum | 512 | 7 | 86282 | 3350 | 0 | 24.162 |  |
| longbook_sum_eng:37 | baseline | 213 | 1 | 15866 | 214 | 0 | 3.815 |  |
| longbook_sum_eng:37 | itersum | 512 | 19 | 275959 | 4791 | 0 | 43.932 |  |
| longbook_sum_eng:38 | baseline | 349 | 1 | 15866 | 350 | 0 | 5.351 |  |
| longbook_sum_eng:38 | itersum | 357 | 13 | 183632 | 3074 | 0 | 28.980 |  |
| longbook_sum_eng:39 | baseline | 149 | 1 | 15865 | 150 | 0 | 3.087 |  |
| longbook_sum_eng:39 | itersum | 414 | 10 | 131265 | 2705 | 0 | 24.159 |  |
| longbook_sum_eng:40 | baseline | 288 | 1 | 15866 | 289 | 0 | 4.667 |  |
| longbook_sum_eng:40 | itersum | 512 | 14 | 199812 | 3910 | 0 | 35.520 |  |
| longbook_sum_eng:41 | baseline | 159 | 1 | 15866 | 160 | 0 | 3.210 |  |
| longbook_sum_eng:41 | itersum | 400 | 8 | 102299 | 2382 | 0 | 20.338 |  |
| longbook_sum_eng:42 | baseline | 186 | 1 | 15865 | 187 | 0 | 3.509 |  |
| longbook_sum_eng:42 | itersum | 512 | 16 | 226405 | 3490 | 0 | 35.788 |  |
| longbook_sum_eng:43 | baseline | 274 | 1 | 15865 | 275 | 0 | 4.501 |  |
| longbook_sum_eng:43 | itersum | 512 | 9 | 117456 | 2260 | 0 | 21.616 |  |
| longbook_sum_eng:44 | baseline | 267 | 0 | 15865 | 268 | 1 | 0.043 |  |
| longbook_sum_eng:44 | itersum | 452 | 0 | 160906 | 2684 | 12 | 1.152 |  |
| longbook_sum_eng:45 | baseline | 182 | 1 | 15865 | 183 | 0 | 3.453 |  |
| longbook_sum_eng:45 | itersum | 281 | 13 | 175381 | 2538 | 0 | 26.170 |  |
| longbook_sum_eng:46 | baseline | 259 | 1 | 15865 | 260 | 0 | 4.323 |  |
| longbook_sum_eng:46 | itersum | 232 | 15 | 213519 | 3410 | 0 | 32.059 |  |
| longbook_sum_eng:47 | baseline | 248 | 1 | 15865 | 249 | 0 | 4.202 |  |
| longbook_sum_eng:47 | itersum | 512 | 16 | 224381 | 3361 | 0 | 35.452 |  |
| longbook_sum_eng:48 | baseline | 451 | 1 | 15865 | 452 | 0 | 6.488 |  |
| longbook_sum_eng:48 | itersum | 445 | 18 | 261231 | 3960 | 0 | 39.005 |  |
| longbook_sum_eng:49 | baseline | 263 | 1 | 15865 | 264 | 0 | 4.390 |  |
| longbook_sum_eng:49 | itersum | 512 | 8 | 99957 | 1912 | 0 | 19.801 |  |

## Разности метрик по ID (itersum минус опорный метод)

| id | bertscore | rouge-1 | rouge-2 | rouge-l |
|---|---|---|---|---|
| cnn_dailymail:0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:10 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:11 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:12 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:13 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:14 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:15 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:16 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:17 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:18 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:19 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:2 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:20 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:21 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:22 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:23 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:24 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:25 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:26 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:27 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:28 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:29 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:3 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:30 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:31 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:32 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:33 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:34 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:35 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:36 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:37 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:38 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:39 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:4 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:40 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:41 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:42 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:43 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:44 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:45 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:46 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:47 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:48 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:49 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:5 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:6 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:7 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:8 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail:9 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_gov_report:0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_gov_report:1 | -0.0035 | -0.0268 | -0.0338 | -0.0086 |
| longbench_gov_report:10 | -0.0262 | -0.1854 | -0.1518 | -0.1508 |
| longbench_gov_report:11 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_gov_report:12 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_gov_report:13 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_gov_report:14 | -0.0158 | -0.0310 | -0.0061 | -0.0073 |
| longbench_gov_report:15 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_gov_report:16 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_gov_report:17 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_gov_report:18 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_gov_report:19 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_gov_report:2 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_gov_report:3 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_gov_report:4 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_gov_report:5 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_gov_report:6 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_gov_report:7 | 0.0204 | -0.0308 | -0.0009 | -0.0103 |
| longbench_gov_report:8 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_gov_report:9 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_multi_news:0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_multi_news:1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_multi_news:10 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_multi_news:11 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_multi_news:12 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_multi_news:13 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_multi_news:14 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_multi_news:2 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_multi_news:3 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_multi_news:4 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_multi_news:5 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_multi_news:6 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_multi_news:7 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_multi_news:8 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_multi_news:9 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_qmsum:0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_qmsum:1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_qmsum:10 | -0.0064 | -0.0345 | -0.0519 | -0.0527 |
| longbench_qmsum:11 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_qmsum:12 | -0.0042 | -0.0268 | 0.0218 | -0.0236 |
| longbench_qmsum:13 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_qmsum:14 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_qmsum:2 | -0.0265 | -0.0739 | -0.0130 | -0.0380 |
| longbench_qmsum:3 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_qmsum:4 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_qmsum:5 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_qmsum:6 | -0.0075 | -0.0250 | 0.0012 | -0.0322 |
| longbench_qmsum:7 | 0.0288 | 0.0253 | 0.0258 | 0.0063 |
| longbench_qmsum:8 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_qmsum:9 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbook_sum_eng:0 | 0.0013 | 0.0012 | 0.0026 | 0.0180 |
| longbook_sum_eng:1 | 0.0180 | 0.1799 | 0.0454 | 0.0572 |
| longbook_sum_eng:10 | -0.0348 | 0.0026 | -0.0061 | -0.0012 |
| longbook_sum_eng:11 | 0.0635 | 0.2176 | 0.0570 | 0.0831 |
| longbook_sum_eng:12 | 0.0170 | 0.0989 | 0.0199 | 0.0283 |
| longbook_sum_eng:13 | -0.0166 | 0.0117 | 0.0219 | 0.0090 |
| longbook_sum_eng:14 | -0.0003 | 0.0971 | 0.0255 | 0.0388 |
| longbook_sum_eng:15 | -0.0076 | 0.0739 | 0.0110 | 0.0271 |
| longbook_sum_eng:16 | -0.0100 | 0.1347 | 0.0136 | 0.0236 |
| longbook_sum_eng:17 | 0.0134 | 0.1309 | 0.0157 | 0.0246 |
| longbook_sum_eng:18 | -0.0243 | 0.0117 | -0.0031 | 0.0115 |
| longbook_sum_eng:19 | 0.0212 | 0.1377 | 0.0234 | 0.0347 |
| longbook_sum_eng:2 | 0.0056 | 0.0952 | 0.0184 | 0.0184 |
| longbook_sum_eng:20 | -0.0084 | 0.1060 | -0.0016 | 0.0274 |
| longbook_sum_eng:21 | 0.0201 | 0.1693 | 0.0388 | 0.0663 |
| longbook_sum_eng:22 | 0.0255 | 0.2155 | 0.0370 | 0.0779 |
| longbook_sum_eng:23 | -0.0181 | 0.0191 | 0.0055 | -0.0010 |
| longbook_sum_eng:24 | 0.0107 | -0.0003 | -0.0041 | -0.0027 |
| longbook_sum_eng:25 | 0.0324 | 0.1288 | 0.0320 | 0.0388 |
| longbook_sum_eng:26 | 0.0088 | 0.1072 | -0.0039 | 0.0238 |
| longbook_sum_eng:27 | 0.0061 | 0.1951 | 0.0415 | 0.0592 |
| longbook_sum_eng:28 | 0.0323 | 0.1939 | 0.0452 | 0.0611 |
| longbook_sum_eng:29 | 0.0157 | 0.2129 | 0.0534 | 0.0542 |
| longbook_sum_eng:3 | -0.0169 | 0.0761 | 0.0113 | 0.0513 |
| longbook_sum_eng:30 | 0.0364 | 0.1686 | 0.0405 | 0.0605 |
| longbook_sum_eng:31 | 0.0189 | -0.0101 | -0.0004 | 0.0049 |
| longbook_sum_eng:32 | -0.0064 | 0.1641 | 0.0146 | 0.0571 |
| longbook_sum_eng:33 | 0.0234 | 0.0557 | 0.0013 | 0.0210 |
| longbook_sum_eng:34 | 0.0223 | 0.1860 | 0.0456 | 0.0553 |
| longbook_sum_eng:35 | -0.0111 | 0.0647 | 0.0155 | 0.0282 |
| longbook_sum_eng:36 | 0.0048 | 0.0175 | 0.0069 | 0.0122 |
| longbook_sum_eng:37 | 0.0013 | 0.1270 | 0.0285 | 0.0377 |
| longbook_sum_eng:38 | 0.0165 | 0.0080 | 0.0208 | -0.0023 |
| longbook_sum_eng:39 | 0.0138 | 0.1891 | 0.0300 | 0.0514 |
| longbook_sum_eng:4 | 0.0212 | 0.1522 | 0.0447 | 0.0686 |
| longbook_sum_eng:40 | -0.0087 | 0.0805 | 0.0109 | 0.0128 |
| longbook_sum_eng:41 | 0.0132 | 0.1626 | 0.0633 | 0.0705 |
| longbook_sum_eng:42 | 0.0191 | 0.1909 | 0.0232 | 0.0566 |
| longbook_sum_eng:43 | 0.0172 | 0.1399 | 0.0651 | 0.0560 |
| longbook_sum_eng:44 | 0.0338 | 0.1191 | 0.0445 | 0.0353 |
| longbook_sum_eng:45 | 0.0072 | 0.0419 | 0.0116 | 0.0157 |
| longbook_sum_eng:46 | 0.0280 | 0.0713 | 0.0289 | 0.0570 |
| longbook_sum_eng:47 | 0.0206 | 0.1185 | 0.0187 | 0.0289 |
| longbook_sum_eng:48 | 0.0431 | 0.0410 | 0.0431 | 0.0146 |
| longbook_sum_eng:49 | 0.0126 | 0.1579 | 0.0316 | 0.0618 |
| longbook_sum_eng:5 | 0.0338 | 0.1191 | 0.0445 | 0.0353 |
| longbook_sum_eng:6 | 0.0042 | 0.1180 | 0.0280 | 0.0525 |
| longbook_sum_eng:7 | 0.0348 | 0.1476 | 0.0555 | 0.0742 |
| longbook_sum_eng:8 | -0.0048 | 0.0483 | 0.0211 | 0.0209 |
| longbook_sum_eng:9 | 0.0093 | 0.0460 | 0.0189 | 0.0187 |
