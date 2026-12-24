# E1: paired comparison report

- generated: 2026-12-24T18:26:29.795216+00:00
- git revision: 31aef46db0a02b3ca8e457c312ad4bf51fbf7c6a
- platform: Linux-7.0.0-44-generic-x86_64-with-glibc2.39
- config: `{"max_input_tokens": 16384, "max_completion_tokens": 512, "overlap_ratio": 0.1, "max_depth": 8, "n_candidates": 1, "n_candidates_final": 1, "sampling_temperatures": [0.0], "language": "en", "grammar_model_en": "agentlans/snowflake-arctic-xs-grammar-classifier", "grammar_model_ru": "s-nlp/ruRoberta-large-RuCoLa-v1", "readability_model_en": "agentlans/deberta-v3-base-readability-v2", "weights": [0.5, 0.5], "min_compression_ratio": 0.95, "prompt_lang": "en", "trace": false, "extra_prompts": {}, "scoring.backend": "auto", "scoring.spacy_package": "itersum_scorers", "client.base_url": "http://localhost:18118/v1", "client.model": "qwen", "client.rate_min_delay": 0.5, "client.rate_max_simultaneous": 4, "client.rate_max_per_minute": 60, "client.retry_times_sec": [2, 2, 2, 2, 2], "client.cache_dir": "/tmp/opencode/e6/llm-cache", "tokenizer.backend": "hf", "tokenizer.name": "Qwen/Qwen2.5-7B-Instruct"}`

## Rows

| id | method | length | requests | input | output | cache | time_s | error |
|---|---|---|---|---|---|---|---|---|
| cnn_dailymail/0 | baseline | 378 | 0 | 790 | 379 | 1 | 1.286 |  |
| cnn_dailymail/0 | itersum | 378 | 0 | 790 | 379 | 1 | 1.109 |  |
| cnn_dailymail/1 | baseline | 363 | 0 | 583 | 364 | 1 | 0.960 |  |
| cnn_dailymail/1 | itersum | 363 | 0 | 583 | 364 | 1 | 0.958 |  |
| cnn_dailymail/2 | baseline | 355 | 0 | 1008 | 356 | 1 | 0.997 |  |
| cnn_dailymail/2 | itersum | 355 | 0 | 1008 | 356 | 1 | 0.966 |  |
| cnn_dailymail/3 | baseline | 117 | 0 | 319 | 118 | 1 | 0.957 |  |
| cnn_dailymail/3 | itersum | 117 | 0 | 319 | 118 | 1 | 0.964 |  |
| cnn_dailymail/4 | baseline | 335 | 0 | 516 | 336 | 1 | 0.969 |  |
| cnn_dailymail/4 | itersum | 335 | 0 | 516 | 336 | 1 | 0.984 |  |
| cnn_dailymail/5 | baseline | 312 | 0 | 645 | 313 | 1 | 0.975 |  |
| cnn_dailymail/5 | itersum | 312 | 0 | 645 | 313 | 1 | 0.965 |  |
| cnn_dailymail/6 | baseline | 461 | 0 | 1101 | 462 | 1 | 0.971 |  |
| cnn_dailymail/6 | itersum | 461 | 0 | 1101 | 462 | 1 | 0.985 |  |
| cnn_dailymail/7 | baseline | 218 | 0 | 563 | 219 | 1 | 0.952 |  |
| cnn_dailymail/7 | itersum | 218 | 0 | 563 | 219 | 1 | 0.957 |  |
| cnn_dailymail/8 | baseline | 245 | 0 | 482 | 246 | 1 | 0.957 |  |
| cnn_dailymail/8 | itersum | 245 | 0 | 482 | 246 | 1 | 0.997 |  |
| cnn_dailymail/9 | baseline | 90 | 0 | 228 | 91 | 1 | 0.964 |  |
| cnn_dailymail/9 | itersum | 90 | 0 | 228 | 91 | 1 | 0.956 |  |
| cnn_dailymail/10 | baseline | 99 | 0 | 221 | 100 | 1 | 0.964 |  |
| cnn_dailymail/10 | itersum | 99 | 0 | 221 | 100 | 1 | 0.953 |  |
| cnn_dailymail/11 | baseline | 374 | 0 | 707 | 375 | 1 | 0.955 |  |
| cnn_dailymail/11 | itersum | 374 | 0 | 707 | 375 | 1 | 0.975 |  |
| cnn_dailymail/12 | baseline | 419 | 0 | 690 | 420 | 1 | 0.962 |  |
| cnn_dailymail/12 | itersum | 419 | 0 | 690 | 420 | 1 | 0.975 |  |
| cnn_dailymail/13 | baseline | 512 | 0 | 1275 | 512 | 1 | 0.956 |  |
| cnn_dailymail/13 | itersum | 512 | 0 | 1275 | 512 | 1 | 0.956 |  |
| cnn_dailymail/14 | baseline | 253 | 0 | 441 | 254 | 1 | 0.963 |  |
| cnn_dailymail/14 | itersum | 253 | 0 | 441 | 254 | 1 | 0.959 |  |
| cnn_dailymail/15 | baseline | 461 | 0 | 1362 | 462 | 1 | 0.992 |  |
| cnn_dailymail/15 | itersum | 461 | 0 | 1362 | 462 | 1 | 0.956 |  |
| cnn_dailymail/16 | baseline | 447 | 0 | 978 | 448 | 1 | 0.957 |  |
| cnn_dailymail/16 | itersum | 447 | 0 | 978 | 448 | 1 | 0.958 |  |
| cnn_dailymail/17 | baseline | 483 | 0 | 1547 | 484 | 1 | 0.996 |  |
| cnn_dailymail/17 | itersum | 483 | 0 | 1547 | 484 | 1 | 0.953 |  |
| cnn_dailymail/18 | baseline | 512 | 0 | 1219 | 512 | 1 | 0.967 |  |
| cnn_dailymail/18 | itersum | 512 | 0 | 1219 | 512 | 1 | 0.962 |  |
| cnn_dailymail/19 | baseline | 300 | 0 | 589 | 301 | 1 | 0.952 |  |
| cnn_dailymail/19 | itersum | 300 | 0 | 589 | 301 | 1 | 0.963 |  |
| cnn_dailymail/20 | baseline | 512 | 0 | 1245 | 512 | 1 | 0.976 |  |
| cnn_dailymail/20 | itersum | 512 | 0 | 1245 | 512 | 1 | 0.957 |  |
| cnn_dailymail/21 | baseline | 512 | 0 | 1048 | 512 | 1 | 0.959 |  |
| cnn_dailymail/21 | itersum | 512 | 0 | 1048 | 512 | 1 | 0.967 |  |
| cnn_dailymail/22 | baseline | 493 | 0 | 1290 | 494 | 1 | 0.974 |  |
| cnn_dailymail/22 | itersum | 493 | 0 | 1290 | 494 | 1 | 0.959 |  |
| cnn_dailymail/23 | baseline | 296 | 0 | 529 | 297 | 1 | 0.962 |  |
| cnn_dailymail/23 | itersum | 296 | 0 | 529 | 297 | 1 | 0.980 |  |
| cnn_dailymail/24 | baseline | 325 | 0 | 577 | 326 | 1 | 0.980 |  |
| cnn_dailymail/24 | itersum | 325 | 0 | 577 | 326 | 1 | 0.958 |  |
| cnn_dailymail/25 | baseline | 512 | 0 | 1354 | 512 | 1 | 0.979 |  |
| cnn_dailymail/25 | itersum | 512 | 0 | 1354 | 512 | 1 | 0.974 |  |
| cnn_dailymail/26 | baseline | 272 | 0 | 438 | 273 | 1 | 0.954 |  |
| cnn_dailymail/26 | itersum | 272 | 0 | 438 | 273 | 1 | 0.952 |  |
| cnn_dailymail/27 | baseline | 493 | 0 | 628 | 494 | 1 | 0.966 |  |
| cnn_dailymail/27 | itersum | 493 | 0 | 628 | 494 | 1 | 0.962 |  |
| cnn_dailymail/28 | baseline | 485 | 0 | 854 | 486 | 1 | 0.953 |  |
| cnn_dailymail/28 | itersum | 485 | 0 | 854 | 486 | 1 | 0.958 |  |
| cnn_dailymail/29 | baseline | 478 | 0 | 868 | 479 | 1 | 0.961 |  |
| cnn_dailymail/29 | itersum | 478 | 0 | 868 | 479 | 1 | 0.966 |  |
| cnn_dailymail/30 | baseline | 280 | 0 | 552 | 281 | 1 | 0.949 |  |
| cnn_dailymail/30 | itersum | 280 | 0 | 552 | 281 | 1 | 0.955 |  |
| cnn_dailymail/31 | baseline | 512 | 0 | 2023 | 512 | 1 | 0.971 |  |
| cnn_dailymail/31 | itersum | 512 | 0 | 2023 | 512 | 1 | 0.962 |  |
| cnn_dailymail/32 | baseline | 495 | 0 | 700 | 496 | 1 | 0.959 |  |
| cnn_dailymail/32 | itersum | 495 | 0 | 700 | 496 | 1 | 0.975 |  |
| cnn_dailymail/33 | baseline | 292 | 0 | 623 | 293 | 1 | 0.966 |  |
| cnn_dailymail/33 | itersum | 292 | 0 | 623 | 293 | 1 | 0.981 |  |
| cnn_dailymail/34 | baseline | 324 | 0 | 490 | 325 | 1 | 0.990 |  |
| cnn_dailymail/34 | itersum | 324 | 0 | 490 | 325 | 1 | 0.960 |  |
| cnn_dailymail/35 | baseline | 499 | 0 | 1044 | 500 | 1 | 0.958 |  |
| cnn_dailymail/35 | itersum | 499 | 0 | 1044 | 500 | 1 | 0.955 |  |
| cnn_dailymail/36 | baseline | 512 | 0 | 1422 | 512 | 1 | 0.967 |  |
| cnn_dailymail/36 | itersum | 512 | 0 | 1422 | 512 | 1 | 0.960 |  |
| cnn_dailymail/37 | baseline | 512 | 0 | 1538 | 512 | 1 | 0.957 |  |
| cnn_dailymail/37 | itersum | 512 | 0 | 1538 | 512 | 1 | 0.976 |  |
| cnn_dailymail/38 | baseline | 410 | 0 | 762 | 411 | 1 | 0.976 |  |
| cnn_dailymail/38 | itersum | 410 | 0 | 762 | 411 | 1 | 0.974 |  |
| cnn_dailymail/39 | baseline | 512 | 0 | 2449 | 512 | 1 | 0.974 |  |
| cnn_dailymail/39 | itersum | 512 | 0 | 2449 | 512 | 1 | 0.982 |  |
| cnn_dailymail/40 | baseline | 173 | 0 | 369 | 174 | 1 | 0.968 |  |
| cnn_dailymail/40 | itersum | 173 | 0 | 369 | 174 | 1 | 0.952 |  |
| cnn_dailymail/41 | baseline | 512 | 0 | 1989 | 512 | 1 | 0.975 |  |
| cnn_dailymail/41 | itersum | 512 | 0 | 1989 | 512 | 1 | 0.980 |  |
| cnn_dailymail/42 | baseline | 254 | 0 | 457 | 255 | 1 | 0.975 |  |
| cnn_dailymail/42 | itersum | 254 | 0 | 457 | 255 | 1 | 0.956 |  |
| cnn_dailymail/43 | baseline | 258 | 0 | 529 | 259 | 1 | 0.972 |  |
| cnn_dailymail/43 | itersum | 258 | 0 | 529 | 259 | 1 | 0.972 |  |
| cnn_dailymail/44 | baseline | 500 | 0 | 986 | 501 | 1 | 0.967 |  |
| cnn_dailymail/44 | itersum | 500 | 0 | 986 | 501 | 1 | 0.955 |  |
| cnn_dailymail/45 | baseline | 145 | 0 | 337 | 146 | 1 | 0.959 |  |
| cnn_dailymail/45 | itersum | 145 | 0 | 337 | 146 | 1 | 1.014 |  |
| cnn_dailymail/46 | baseline | 167 | 0 | 436 | 168 | 1 | 0.964 |  |
| cnn_dailymail/46 | itersum | 167 | 0 | 436 | 168 | 1 | 0.966 |  |
| cnn_dailymail/47 | baseline | 457 | 0 | 1330 | 458 | 1 | 0.968 |  |
| cnn_dailymail/47 | itersum | 457 | 0 | 1330 | 458 | 1 | 0.995 |  |
| cnn_dailymail/48 | baseline | 484 | 0 | 673 | 485 | 1 | 0.963 |  |
| cnn_dailymail/48 | itersum | 484 | 0 | 673 | 485 | 1 | 0.968 |  |
| cnn_dailymail/49 | baseline | 155 | 0 | 327 | 156 | 1 | 0.966 |  |
| cnn_dailymail/49 | itersum | 155 | 0 | 327 | 156 | 1 | 0.955 |  |
| longbench_gov_report/0 | baseline | 292 | 0 | 11133 | 293 | 1 | 1.016 |  |
| longbench_gov_report/0 | itersum | 292 | 0 | 11133 | 293 | 1 | 1.007 |  |
| longbench_gov_report/1 | baseline | 512 | 0 | 15881 | 512 | 1 | 1.012 |  |
| longbench_gov_report/1 | itersum | 512 | 0 | 19646 | 1536 | 3 | 2.072 |  |
| longbench_gov_report/2 | baseline | 437 | 0 | 9868 | 438 | 1 | 1.084 |  |
| longbench_gov_report/2 | itersum | 437 | 0 | 9868 | 438 | 1 | 0.995 |  |
| longbench_gov_report/3 | baseline | 356 | 0 | 8849 | 357 | 1 | 0.996 |  |
| longbench_gov_report/3 | itersum | 356 | 0 | 8849 | 357 | 1 | 0.991 |  |
| longbench_gov_report/4 | baseline | 363 | 0 | 13036 | 364 | 1 | 1.015 |  |
| longbench_gov_report/4 | itersum | 363 | 0 | 13036 | 364 | 1 | 1.031 |  |
| longbench_gov_report/5 | baseline | 512 | 0 | 8229 | 512 | 1 | 1.014 |  |
| longbench_gov_report/5 | itersum | 512 | 0 | 8229 | 512 | 1 | 0.991 |  |
| longbench_gov_report/6 | baseline | 368 | 0 | 4357 | 369 | 1 | 0.988 |  |
| longbench_gov_report/6 | itersum | 368 | 0 | 4357 | 369 | 1 | 0.988 |  |
| longbench_gov_report/7 | baseline | 512 | 0 | 15881 | 512 | 1 | 1.032 |  |
| longbench_gov_report/7 | itersum | 512 | 0 | 18652 | 1536 | 3 | 2.083 |  |
| longbench_gov_report/8 | baseline | 512 | 0 | 4234 | 512 | 1 | 0.989 |  |
| longbench_gov_report/8 | itersum | 512 | 0 | 4234 | 512 | 1 | 0.992 |  |
| longbench_gov_report/9 | baseline | 429 | 0 | 15408 | 430 | 1 | 1.034 |  |
| longbench_gov_report/9 | itersum | 429 | 0 | 15408 | 430 | 1 | 1.028 |  |
| longbench_gov_report/10 | baseline | 512 | 0 | 15881 | 512 | 1 | 1.053 |  |
| longbench_gov_report/10 | itersum | 512 | 0 | 22266 | 1536 | 3 | 2.246 |  |
| longbench_gov_report/11 | baseline | 379 | 0 | 10760 | 380 | 1 | 1.079 |  |
| longbench_gov_report/11 | itersum | 379 | 0 | 10760 | 380 | 1 | 1.030 |  |
| longbench_gov_report/12 | baseline | 491 | 0 | 11377 | 492 | 1 | 1.038 |  |
| longbench_gov_report/12 | itersum | 491 | 0 | 11377 | 492 | 1 | 1.031 |  |
| longbench_gov_report/13 | baseline | 317 | 0 | 8945 | 318 | 1 | 1.011 |  |
| longbench_gov_report/13 | itersum | 317 | 0 | 8945 | 318 | 1 | 1.009 |  |
| longbench_gov_report/14 | baseline | 512 | 0 | 15881 | 512 | 1 | 1.043 |  |
| longbench_gov_report/14 | itersum | 512 | 0 | 22043 | 1522 | 3 | 2.118 |  |
| longbench_gov_report/15 | baseline | 443 | 0 | 7680 | 444 | 1 | 1.029 |  |
| longbench_gov_report/15 | itersum | 443 | 0 | 7680 | 444 | 1 | 1.001 |  |
| longbench_gov_report/16 | baseline | 300 | 0 | 5485 | 301 | 1 | 1.029 |  |
| longbench_gov_report/16 | itersum | 300 | 0 | 5485 | 301 | 1 | 1.000 |  |
| longbench_gov_report/17 | baseline | 502 | 0 | 10665 | 503 | 1 | 1.018 |  |
| longbench_gov_report/17 | itersum | 502 | 0 | 10665 | 503 | 1 | 1.019 |  |
| longbench_gov_report/18 | baseline | 512 | 0 | 6714 | 512 | 1 | 1.012 |  |
| longbench_gov_report/18 | itersum | 512 | 0 | 6714 | 512 | 1 | 1.016 |  |
| longbench_gov_report/19 | baseline | 512 | 0 | 4354 | 512 | 1 | 0.986 |  |
| longbench_gov_report/19 | itersum | 512 | 0 | 4354 | 512 | 1 | 0.995 |  |
| longbench_multi_news/0 | baseline | 483 | 0 | 2782 | 484 | 1 | 0.983 |  |
| longbench_multi_news/0 | itersum | 483 | 0 | 2782 | 484 | 1 | 0.983 |  |
| longbench_multi_news/1 | baseline | 512 | 0 | 1802 | 512 | 1 | 0.980 |  |
| longbench_multi_news/1 | itersum | 512 | 0 | 1802 | 512 | 1 | 0.986 |  |
| longbench_multi_news/2 | baseline | 512 | 0 | 1750 | 512 | 1 | 0.990 |  |
| longbench_multi_news/2 | itersum | 512 | 0 | 1750 | 512 | 1 | 0.988 |  |
| longbench_multi_news/3 | baseline | 415 | 0 | 1818 | 416 | 1 | 0.989 |  |
| longbench_multi_news/3 | itersum | 415 | 0 | 1818 | 416 | 1 | 0.981 |  |
| longbench_multi_news/4 | baseline | 196 | 0 | 668 | 197 | 1 | 0.983 |  |
| longbench_multi_news/4 | itersum | 196 | 0 | 668 | 197 | 1 | 1.086 |  |
| longbench_multi_news/5 | baseline | 512 | 0 | 1518 | 512 | 1 | 0.983 |  |
| longbench_multi_news/5 | itersum | 512 | 0 | 1518 | 512 | 1 | 0.987 |  |
| longbench_multi_news/6 | baseline | 512 | 0 | 2970 | 512 | 1 | 0.984 |  |
| longbench_multi_news/6 | itersum | 512 | 0 | 2970 | 512 | 1 | 0.989 |  |
| longbench_multi_news/7 | baseline | 325 | 0 | 693 | 326 | 1 | 0.982 |  |
| longbench_multi_news/7 | itersum | 325 | 0 | 693 | 326 | 1 | 0.978 |  |
| longbench_multi_news/8 | baseline | 512 | 0 | 1878 | 512 | 1 | 0.998 |  |
| longbench_multi_news/8 | itersum | 512 | 0 | 1878 | 512 | 1 | 0.993 |  |
| longbench_multi_news/9 | baseline | 512 | 0 | 1946 | 512 | 1 | 1.023 |  |
| longbench_multi_news/9 | itersum | 512 | 0 | 1946 | 512 | 1 | 1.090 |  |
| longbench_multi_news/10 | baseline | 456 | 0 | 3128 | 457 | 1 | 0.994 |  |
| longbench_multi_news/10 | itersum | 456 | 0 | 3128 | 457 | 1 | 0.997 |  |
| longbench_multi_news/11 | baseline | 508 | 0 | 1645 | 509 | 1 | 0.987 |  |
| longbench_multi_news/11 | itersum | 508 | 0 | 1645 | 509 | 1 | 1.006 |  |
| longbench_multi_news/12 | baseline | 512 | 0 | 870 | 512 | 1 | 0.978 |  |
| longbench_multi_news/12 | itersum | 512 | 0 | 870 | 512 | 1 | 0.995 |  |
| longbench_multi_news/13 | baseline | 512 | 0 | 3091 | 512 | 1 | 0.982 |  |
| longbench_multi_news/13 | itersum | 512 | 0 | 3091 | 512 | 1 | 1.024 |  |
| longbench_multi_news/14 | baseline | 415 | 0 | 1070 | 416 | 1 | 0.996 |  |
| longbench_multi_news/14 | itersum | 415 | 0 | 1070 | 416 | 1 | 0.985 |  |
| longbench_qmsum/0 | baseline | 125 | 0 | 10129 | 126 | 1 | 1.011 |  |
| longbench_qmsum/0 | itersum | 125 | 0 | 10129 | 126 | 1 | 1.022 |  |
| longbench_qmsum/1 | baseline | 83 | 0 | 10337 | 84 | 1 | 1.030 |  |
| longbench_qmsum/1 | itersum | 83 | 0 | 10337 | 84 | 1 | 1.028 |  |
| longbench_qmsum/2 | baseline | 147 | 0 | 15881 | 148 | 1 | 1.033 |  |
| longbench_qmsum/2 | itersum | 195 | 0 | 18966 | 441 | 3 | 2.096 |  |
| longbench_qmsum/3 | baseline | 114 | 0 | 15406 | 115 | 1 | 1.053 |  |
| longbench_qmsum/3 | itersum | 114 | 0 | 15406 | 115 | 1 | 1.034 |  |
| longbench_qmsum/4 | baseline | 90 | 0 | 15703 | 91 | 1 | 1.044 |  |
| longbench_qmsum/4 | itersum | 90 | 0 | 15703 | 91 | 1 | 1.055 |  |
| longbench_qmsum/5 | baseline | 114 | 0 | 6739 | 115 | 1 | 1.033 |  |
| longbench_qmsum/5 | itersum | 114 | 0 | 6739 | 115 | 1 | 1.002 |  |
| longbench_qmsum/6 | baseline | 330 | 0 | 15881 | 331 | 1 | 1.063 |  |
| longbench_qmsum/6 | itersum | 201 | 0 | 20628 | 457 | 3 | 2.120 |  |
| longbench_qmsum/7 | baseline | 183 | 0 | 15881 | 184 | 1 | 1.043 |  |
| longbench_qmsum/7 | itersum | 176 | 0 | 20438 | 398 | 3 | 2.110 |  |
| longbench_qmsum/8 | baseline | 46 | 0 | 5688 | 47 | 1 | 1.019 |  |
| longbench_qmsum/8 | itersum | 46 | 0 | 5688 | 47 | 1 | 0.999 |  |
| longbench_qmsum/9 | baseline | 44 | 0 | 11373 | 45 | 1 | 1.043 |  |
| longbench_qmsum/9 | itersum | 44 | 0 | 11373 | 45 | 1 | 1.023 |  |
| longbench_qmsum/10 | baseline | 195 | 0 | 15881 | 196 | 1 | 1.039 |  |
| longbench_qmsum/10 | itersum | 280 | 0 | 17959 | 609 | 3 | 2.070 |  |
| longbench_qmsum/11 | baseline | 74 | 0 | 10124 | 75 | 1 | 1.017 |  |
| longbench_qmsum/11 | itersum | 74 | 0 | 10124 | 75 | 1 | 1.102 |  |
| longbench_qmsum/12 | baseline | 210 | 0 | 15881 | 211 | 1 | 1.057 |  |
| longbench_qmsum/12 | itersum | 180 | 0 | 18283 | 412 | 3 | 2.161 |  |
| longbench_qmsum/13 | baseline | 78 | 0 | 15410 | 79 | 1 | 1.065 |  |
| longbench_qmsum/13 | itersum | 78 | 0 | 15410 | 79 | 1 | 1.045 |  |
| longbench_qmsum/14 | baseline | 80 | 0 | 10209 | 81 | 1 | 1.040 |  |
| longbench_qmsum/14 | itersum | 80 | 0 | 10209 | 81 | 1 | 1.026 |  |
| longbook_sum_eng/0 | baseline | 512 | 0 | 15880 | 512 | 1 | 1.072 |  |
| longbook_sum_eng/0 | itersum | 512 | 0 | 454983 | 10992 | 30 | 5.552 |  |
| longbook_sum_eng/1 | baseline | 461 | 0 | 15881 | 462 | 1 | 1.096 |  |
| longbook_sum_eng/1 | itersum | 512 | 0 | 100183 | 3042 | 8 | 2.791 |  |
| longbook_sum_eng/2 | baseline | 341 | 0 | 15880 | 342 | 1 | 1.098 |  |
| longbook_sum_eng/2 | itersum | 512 | 0 | 273127 | 6652 | 20 | 4.249 |  |
| longbook_sum_eng/3 | baseline | 512 | 0 | 15881 | 512 | 1 | 1.103 |  |
| longbook_sum_eng/3 | itersum | 512 | 0 | 103877 | 2586 | 9 | 2.844 |  |
| longbook_sum_eng/4 | baseline | 343 | 0 | 15881 | 344 | 1 | 1.238 |  |
| longbook_sum_eng/4 | itersum | 512 | 0 | 153993 | 3801 | 12 | 3.360 |  |
| longbook_sum_eng/5 | baseline | 512 | 0 | 15880 | 512 | 1 | 1.111 |  |
| longbook_sum_eng/5 | itersum | 512 | 0 | 162964 | 4604 | 12 | 3.435 |  |
| longbook_sum_eng/6 | baseline | 512 | 0 | 15881 | 512 | 1 | 1.123 |  |
| longbook_sum_eng/6 | itersum | 512 | 0 | 179452 | 4498 | 14 | 3.788 |  |
| longbook_sum_eng/7 | baseline | 368 | 0 | 15881 | 369 | 1 | 1.110 |  |
| longbook_sum_eng/7 | itersum | 512 | 0 | 107920 | 2597 | 9 | 3.055 |  |
| longbook_sum_eng/8 | baseline | 512 | 0 | 15881 | 512 | 1 | 1.136 |  |
| longbook_sum_eng/8 | itersum | 512 | 0 | 292197 | 5391 | 22 | 4.770 |  |
| longbook_sum_eng/9 | baseline | 512 | 0 | 15881 | 512 | 1 | 1.130 |  |
| longbook_sum_eng/9 | itersum | 512 | 0 | 618376 | 12605 | 44 | 8.229 |  |
| longbook_sum_eng/10 | baseline | 403 | 0 | 15881 | 404 | 1 | 1.131 |  |
| longbook_sum_eng/10 | itersum | 512 | 0 | 441808 | 9394 | 33 | 6.524 |  |
| longbook_sum_eng/11 | baseline | 487 | 0 | 15881 | 488 | 1 | 1.145 |  |
| longbook_sum_eng/11 | itersum | 512 | 0 | 102973 | 2549 | 9 | 3.127 |  |
| longbook_sum_eng/12 | baseline | 396 | 0 | 15881 | 397 | 1 | 1.194 |  |
| longbook_sum_eng/12 | itersum | 512 | 0 | 305889 | 7256 | 23 | 5.284 |  |
| longbook_sum_eng/13 | baseline | 310 | 0 | 15881 | 311 | 1 | 1.142 |  |
| longbook_sum_eng/13 | itersum | 512 | 0 | 235648 | 6070 | 18 | 4.434 |  |
| longbook_sum_eng/14 | baseline | 459 | 0 | 15881 | 460 | 1 | 1.151 |  |
| longbook_sum_eng/14 | itersum | 512 | 0 | 877442 | 34030 | 121 | 11.635 |  |
| longbook_sum_eng/15 | baseline | 327 | 0 | 15881 | 328 | 1 | 1.196 |  |
| longbook_sum_eng/15 | itersum | 512 | 0 | 698664 | 15976 | 50 | 9.009 |  |
| longbook_sum_eng/16 | baseline | 389 | 0 | 15881 | 390 | 1 | 1.177 |  |
| longbook_sum_eng/16 | itersum | 512 | 0 | 93379 | 2793 | 8 | 3.039 |  |
| longbook_sum_eng/17 | baseline | 479 | 0 | 15881 | 480 | 1 | 1.163 |  |
| longbook_sum_eng/17 | itersum | 512 | 0 | 151870 | 3482 | 12 | 3.588 |  |
| longbook_sum_eng/18 | baseline | 198 | 0 | 15881 | 199 | 1 | 1.163 |  |
| longbook_sum_eng/18 | itersum | 512 | 0 | 303312 | 6483 | 23 | 5.169 |  |
| longbook_sum_eng/19 | baseline | 512 | 0 | 15880 | 512 | 1 | 1.189 |  |
| longbook_sum_eng/19 | itersum | 512 | 0 | 463076 | 10227 | 31 | 6.705 |  |
| longbook_sum_eng/20 | baseline | 365 | 0 | 15881 | 366 | 1 | 1.177 |  |
| longbook_sum_eng/20 | itersum | 512 | 0 | 105345 | 2854 | 9 | 3.273 |  |
| longbook_sum_eng/21 | baseline | 208 | 0 | 15881 | 209 | 1 | 1.236 |  |
| longbook_sum_eng/21 | itersum | 512 | 0 | 165919 | 4493 | 13 | 3.691 |  |
| longbook_sum_eng/22 | baseline | 422 | 0 | 15880 | 423 | 1 | 1.183 |  |
| longbook_sum_eng/22 | itersum | 512 | 0 | 242437 | 4998 | 17 | 4.550 |  |
| longbook_sum_eng/23 | baseline | 428 | 0 | 15881 | 429 | 1 | 1.185 |  |
| longbook_sum_eng/23 | itersum | 512 | 0 | 140173 | 4007 | 11 | 3.557 |  |
| longbook_sum_eng/24 | baseline | 512 | 0 | 15881 | 512 | 1 | 1.194 |  |
| longbook_sum_eng/24 | itersum | 512 | 0 | 206544 | 5977 | 16 | 4.415 |  |
| longbook_sum_eng/25 | baseline | 512 | 0 | 15880 | 512 | 1 | 1.204 |  |
| longbook_sum_eng/25 | itersum | 512 | 0 | 208483 | 4852 | 15 | 4.318 |  |
| longbook_sum_eng/26 | baseline | 512 | 0 | 15880 | 512 | 1 | 1.196 |  |
| longbook_sum_eng/26 | itersum | 512 | 0 | 223703 | 6851 | 16 | 4.510 |  |
| longbook_sum_eng/27 | baseline | 404 | 0 | 15880 | 405 | 1 | 1.193 |  |
| longbook_sum_eng/27 | itersum | 512 | 0 | 252226 | 4886 | 17 | 4.845 |  |
| longbook_sum_eng/28 | baseline | 512 | 0 | 15880 | 512 | 1 | 1.202 |  |
| longbook_sum_eng/28 | itersum | 512 | 0 | 304127 | 7554 | 21 | 5.352 |  |
| longbook_sum_eng/29 | baseline | 330 | 0 | 15880 | 331 | 1 | 1.211 |  |
| longbook_sum_eng/29 | itersum | 512 | 0 | 83185 | 2925 | 7 | 3.159 |  |
| longbook_sum_eng/30 | baseline | 512 | 0 | 15880 | 512 | 1 | 1.211 |  |
| longbook_sum_eng/30 | itersum | 447 | 0 | 167519 | 3938 | 12 | 4.070 |  |
| longbook_sum_eng/31 | baseline | 512 | 0 | 15881 | 512 | 1 | 1.196 |  |
| longbook_sum_eng/31 | itersum | 512 | 0 | 106210 | 2653 | 8 | 3.217 |  |
| longbook_sum_eng/32 | baseline | 512 | 0 | 15881 | 512 | 1 | 1.214 |  |
| longbook_sum_eng/32 | itersum | 512 | 0 | 242697 | 6097 | 17 | 4.910 |  |
| longbook_sum_eng/33 | baseline | 390 | 0 | 15880 | 391 | 1 | 1.223 |  |
| longbook_sum_eng/33 | itersum | 512 | 0 | 133896 | 3182 | 10 | 3.560 |  |
| longbook_sum_eng/34 | baseline | 397 | 0 | 15881 | 398 | 1 | 1.225 |  |
| longbook_sum_eng/34 | itersum | 512 | 0 | 142063 | 3411 | 10 | 3.653 |  |
| longbook_sum_eng/35 | baseline | 425 | 0 | 15881 | 426 | 1 | 1.212 |  |
| longbook_sum_eng/35 | itersum | 512 | 0 | 438922 | 12224 | 29 | 6.740 |  |
| longbook_sum_eng/36 | baseline | 512 | 0 | 15881 | 512 | 1 | 1.215 |  |
| longbook_sum_eng/36 | itersum | 512 | 0 | 86445 | 3378 | 7 | 3.163 |  |
| longbook_sum_eng/37 | baseline | 512 | 0 | 15881 | 512 | 1 | 1.208 |  |
| longbook_sum_eng/37 | itersum | 512 | 0 | 278217 | 6534 | 19 | 5.088 |  |
| longbook_sum_eng/38 | baseline | 512 | 0 | 15881 | 512 | 1 | 1.216 |  |
| longbook_sum_eng/38 | itersum | 512 | 0 | 184788 | 4150 | 13 | 4.264 |  |
| longbook_sum_eng/39 | baseline | 512 | 0 | 15880 | 512 | 1 | 1.216 |  |
| longbook_sum_eng/39 | itersum | 512 | 0 | 132696 | 4013 | 10 | 3.776 |  |
| longbook_sum_eng/40 | baseline | 461 | 0 | 15881 | 462 | 1 | 1.223 |  |
| longbook_sum_eng/40 | itersum | 512 | 0 | 201874 | 5681 | 14 | 4.376 |  |
| longbook_sum_eng/41 | baseline | 512 | 0 | 15881 | 512 | 1 | 1.212 |  |
| longbook_sum_eng/41 | itersum | 512 | 0 | 103371 | 3471 | 8 | 3.285 |  |
| longbook_sum_eng/42 | baseline | 512 | 0 | 15880 | 512 | 1 | 1.222 |  |
| longbook_sum_eng/42 | itersum | 512 | 0 | 229048 | 5832 | 16 | 4.615 |  |
| longbook_sum_eng/43 | baseline | 462 | 0 | 15880 | 463 | 1 | 1.239 |  |
| longbook_sum_eng/43 | itersum | 512 | 0 | 118657 | 3292 | 9 | 3.454 |  |
| longbook_sum_eng/44 | baseline | 512 | 0 | 15880 | 512 | 1 | 1.243 |  |
| longbook_sum_eng/44 | itersum | 512 | 0 | 162964 | 4604 | 12 | 3.955 |  |
| longbook_sum_eng/45 | baseline | 512 | 0 | 15880 | 512 | 1 | 1.226 |  |
| longbook_sum_eng/45 | itersum | 512 | 0 | 177504 | 4665 | 13 | 4.110 |  |
| longbook_sum_eng/46 | baseline | 512 | 0 | 15880 | 512 | 1 | 1.253 |  |
| longbook_sum_eng/46 | itersum | 512 | 0 | 214884 | 4746 | 15 | 4.589 |  |
| longbook_sum_eng/47 | baseline | 451 | 0 | 15880 | 452 | 1 | 1.235 |  |
| longbook_sum_eng/47 | itersum | 512 | 0 | 227777 | 6489 | 16 | 4.623 |  |
| longbook_sum_eng/48 | baseline | 512 | 0 | 15880 | 512 | 1 | 1.231 |  |
| longbook_sum_eng/48 | itersum | 512 | 0 | 264254 | 6586 | 18 | 5.013 |  |
| longbook_sum_eng/49 | baseline | 512 | 0 | 15880 | 512 | 1 | 1.224 |  |
| longbook_sum_eng/49 | itersum | 512 | 0 | 101524 | 3337 | 8 | 3.363 |  |

## Metric deltas (itersum − baseline) per ID

| id | bertscore | rouge-1 | rouge-2 | rouge-l |
|---|---|---|---|---|
| cnn_dailymail/0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/10 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/11 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/12 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/13 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/14 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/15 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/16 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/17 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/18 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/19 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/2 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/20 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/21 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/22 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/23 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/24 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/25 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/26 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/27 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/28 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/29 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/3 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/30 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/31 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/32 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/33 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/34 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/35 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/36 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/37 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/38 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/39 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/4 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/40 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/41 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/42 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/43 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/44 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/45 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/46 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/47 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/48 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/49 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/5 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/6 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/7 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/8 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cnn_dailymail/9 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_gov_report/0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_gov_report/1 | 0.0320 | 0.0947 | 0.0685 | 0.0484 |
| longbench_gov_report/10 | -0.0063 | -0.0476 | -0.0534 | -0.0090 |
| longbench_gov_report/11 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_gov_report/12 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_gov_report/13 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_gov_report/14 | -0.0172 | -0.0180 | -0.0091 | -0.0134 |
| longbench_gov_report/15 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_gov_report/16 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_gov_report/17 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_gov_report/18 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_gov_report/19 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_gov_report/2 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_gov_report/3 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_gov_report/4 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_gov_report/5 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_gov_report/6 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_gov_report/7 | 0.0293 | 0.0626 | 0.0837 | 0.0395 |
| longbench_gov_report/8 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_gov_report/9 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_multi_news/0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_multi_news/1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_multi_news/10 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_multi_news/11 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_multi_news/12 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_multi_news/13 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_multi_news/14 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_multi_news/2 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_multi_news/3 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_multi_news/4 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_multi_news/5 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_multi_news/6 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_multi_news/7 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_multi_news/8 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_multi_news/9 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_qmsum/0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_qmsum/1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_qmsum/10 | -0.0064 | -0.0514 | -0.0274 | -0.0516 |
| longbench_qmsum/11 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_qmsum/12 | 0.0218 | 0.0615 | 0.0258 | 0.0145 |
| longbench_qmsum/13 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_qmsum/14 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_qmsum/2 | -0.0009 | -0.0409 | 0.0373 | 0.0107 |
| longbench_qmsum/3 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_qmsum/4 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_qmsum/5 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_qmsum/6 | -0.0070 | 0.0695 | 0.0065 | 0.0335 |
| longbench_qmsum/7 | 0.0200 | 0.0768 | 0.0400 | 0.0150 |
| longbench_qmsum/8 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbench_qmsum/9 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| longbook_sum_eng/0 | 0.0134 | -0.0142 | -0.0165 | -0.0118 |
| longbook_sum_eng/1 | 0.0053 | -0.0430 | -0.0166 | -0.0119 |
| longbook_sum_eng/10 | 0.0213 | 0.0682 | 0.0371 | 0.0143 |
| longbook_sum_eng/11 | 0.0241 | 0.0266 | 0.0344 | 0.0142 |
| longbook_sum_eng/12 | 0.0146 | 0.0246 | 0.0170 | 0.0116 |
| longbook_sum_eng/13 | 0.0043 | 0.0907 | 0.0224 | 0.0323 |
| longbook_sum_eng/14 | 0.0092 | 0.0256 | 0.0077 | 0.0190 |
| longbook_sum_eng/15 | -0.0059 | 0.0821 | 0.0139 | 0.0368 |
| longbook_sum_eng/16 | 0.0564 | 0.0411 | 0.0583 | 0.0152 |
| longbook_sum_eng/17 | 0.0079 | -0.0010 | -0.0202 | -0.0045 |
| longbook_sum_eng/18 | -0.0035 | 0.0885 | 0.0187 | 0.0375 |
| longbook_sum_eng/19 | 0.0084 | -0.0166 | -0.0010 | -0.0004 |
| longbook_sum_eng/2 | 0.0172 | 0.0878 | 0.0329 | 0.0305 |
| longbook_sum_eng/20 | -0.0021 | -0.0239 | -0.0341 | -0.0082 |
| longbook_sum_eng/21 | 0.0198 | 0.1264 | 0.0296 | 0.0420 |
| longbook_sum_eng/22 | 0.0071 | 0.0979 | 0.0548 | 0.0326 |
| longbook_sum_eng/23 | 0.0157 | -0.0121 | -0.0018 | 0.0145 |
| longbook_sum_eng/24 | 0.0065 | 0.0157 | 0.0332 | 0.0095 |
| longbook_sum_eng/25 | 0.0356 | 0.0727 | 0.0668 | 0.0445 |
| longbook_sum_eng/26 | -0.0263 | -0.0874 | -0.0307 | -0.0183 |
| longbook_sum_eng/27 | 0.0121 | 0.0958 | 0.0386 | 0.0471 |
| longbook_sum_eng/28 | 0.0220 | 0.0231 | 0.0125 | 0.0052 |
| longbook_sum_eng/29 | 0.0128 | 0.1030 | 0.0374 | 0.0174 |
| longbook_sum_eng/3 | 0.0225 | 0.0577 | 0.0281 | 0.0331 |
| longbook_sum_eng/30 | 0.0390 | -0.0197 | 0.0112 | 0.0013 |
| longbook_sum_eng/31 | 0.0311 | 0.0782 | 0.0575 | 0.0015 |
| longbook_sum_eng/32 | 0.0208 | 0.0374 | 0.0259 | 0.0031 |
| longbook_sum_eng/33 | 0.0022 | 0.0444 | -0.0057 | 0.0131 |
| longbook_sum_eng/34 | 0.0079 | 0.0483 | 0.0005 | 0.0150 |
| longbook_sum_eng/35 | 0.0002 | 0.0012 | -0.0217 | 0.0034 |
| longbook_sum_eng/36 | 0.0015 | 0.0203 | -0.0008 | -0.0046 |
| longbook_sum_eng/37 | -0.0053 | 0.0053 | 0.0056 | -0.0058 |
| longbook_sum_eng/38 | 0.0137 | 0.0380 | 0.0173 | 0.0198 |
| longbook_sum_eng/39 | 0.0005 | 0.0041 | 0.0257 | -0.0018 |
| longbook_sum_eng/4 | 0.0077 | 0.0632 | 0.0083 | 0.0138 |
| longbook_sum_eng/40 | -0.0004 | -0.0141 | 0.0185 | -0.0273 |
| longbook_sum_eng/41 | -0.0003 | 0.0049 | 0.0032 | 0.0006 |
| longbook_sum_eng/42 | 0.0055 | -0.0313 | 0.0029 | -0.0196 |
| longbook_sum_eng/43 | -0.0012 | 0.0271 | 0.0175 | 0.0074 |
| longbook_sum_eng/44 | 0.0047 | 0.0026 | 0.0241 | 0.0084 |
| longbook_sum_eng/45 | 0.0182 | 0.0011 | 0.0288 | -0.0118 |
| longbook_sum_eng/46 | 0.0161 | 0.0283 | 0.0165 | 0.0125 |
| longbook_sum_eng/47 | 0.0104 | 0.0225 | -0.0035 | 0.0049 |
| longbook_sum_eng/48 | 0.0256 | 0.0910 | 0.0428 | 0.0241 |
| longbook_sum_eng/49 | 0.0326 | 0.0728 | 0.0496 | 0.0376 |
| longbook_sum_eng/5 | 0.0047 | 0.0026 | 0.0241 | 0.0084 |
| longbook_sum_eng/6 | 0.0354 | 0.0614 | 0.0281 | 0.0080 |
| longbook_sum_eng/7 | 0.0287 | 0.0760 | 0.0566 | 0.0278 |
| longbook_sum_eng/8 | -0.0028 | -0.0191 | -0.0040 | -0.0152 |
| longbook_sum_eng/9 | 0.0009 | 0.0121 | 0.0197 | 0.0068 |
