# E6. EN sample, 2026-12-29

[Русский](E6-en-ladder_ru.md)

[Aggregates](ladder/summary.json) · [Paired run](E1-paired.md) · [Protocol](../specifications/E6-en-ladder.md)

`Qwen2.5-7B-Instruct`, vLLM ngpu09 GPU5 job 140648, port 18207, lm-eval `65a25f43`, `data/config_en_qwen.json`. 150 examples, no skips. The summary lists configured revisions; loaded revisions and metric hashes require verification. `samples.json` and `paired_docs.jsonl` contain full texts and stay local. See [file checksums](ladder/sample-hashes.json).

| Task | IDs | Native | E2 ROUGE-1 | E2 ROUGE-2 | E2 ROUGE-L | E2 BERTScore |
|---|---:|---:|---:|---:|---:|---:|
| cnn_dailymail | 50 | 0.1642 | 0.247 | 0.077 | 0.171 | 0.746 |
| longbench_gov_report | 20 | 0.2978 | 0.436 | 0.153 | 0.214 | 0.778 |
| longbench_multi_news | 15 | 0.2180 | 0.395 | 0.095 | 0.188 | 0.755 |
| longbench_qmsum | 15 | 0.1858 | 0.264 | 0.047 | 0.166 | 0.739 |
| longbook_sum_eng | 50 | 0.2574 | 0.365 | 0.081 | 0.158 | 0.755 |

Native scores use each task’s own definition. CNN requests stop at a newline; LongBench requests specify 512 output tokens, books 1 200. The books cover 49 unique sources. QMSum needs E5-D6 verification. GovReport ROUGE-2 is informational.
