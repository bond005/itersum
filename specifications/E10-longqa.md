# E10. Multihop QA

[Русский](E10-longqa_ru.md) · [Plan](PLAN.md)

**Partial.** The API accepts `question`, [E5](E5-lm-eval.md) has context parsers for all five tasks (`parse_qmsum_context`, `parse_longbench_qa_context`, `parse_libra_context`), the LIBRA local YAMLs (`ru_2wikimultihopqa`, `librusec_mhqa`) with EM/token-F1 and both QA configs (`data/config_en_qwen_qa.json`, `data/config_ru_meno_qa.json`) exist. The [source inventory](../reports/E10-longqa.md) is written. Deviation: native LongBench caps of 32 tokens sit below the 64-token config floor (B1) — `effective_config` raises them to 64. Pilots passed on both languages and all windows (16k/4k, plus 2k for RU): the question reaches every fold, answers follow the evidence-only instruction. Full splits and the report remain open.

## E10-D1. Protocol

**Required, no run yet.** Before generation, create the source inventory in `reports/E10-longqa.md` and its translation. For every candidate record the source URL and terms, revision, split, IDs, field mapping, verified example, token-length distribution, scoring rules and eligibility decision. Require at least one eligible RU task and all three EN tasks. Register the exact task names and separators, verify the two config files below and pilot both windows on both languages. A missing RU source keeps E10 open; E10-D2 cannot substitute. Report missing answers, prompt hashes and per-task sample counts.

Test whether facts from distant fragments survive reduction. EN: LongBench `2wikimqa`, `hotpotqa`, `musique`. RU candidates from [LIBRA](https://huggingface.co/datasets/ai-forever/LIBRA): `ru_2wikimultihopqa`, `librusec_mhqa`; optional `ru_babilong_qa*`. Before selection verify rights, revision, field layout, context lengths, question provenance, reference answers and native metrics. Freeze eligible tasks and IDs. If no RU task qualifies, report the unmet requirement.

Register task parsers and separators in `ItersumLM` with local YAML where needed. Pass `(question, document)` through [E5](E5-lm-eval.md). Store `extra_prompts` and provenance in `data/config_en_qwen_qa.json` and `data/config_ru_meno_qa.json`. At each level extract facts relevant to the question. Answer from available evidence only; indicate insufficient evidence. Keep references out of generation.

Compare prefix and hierarchy at 16 384 and 4 096 tokens with the same IDs, question, model and answer budget. Optional diagnostic: 2 048. Add full single pass when the model fits the whole document. Record actual R and depth. Report native metrics, exact match (EM) and F1 by task and window with definitions, counts and plots. Label additional metrics explicitly. Keep `reports/E10-longqa` separate from §9.2.

On shared IDs, `Recovery = (F1_hierarchy − F1_prefix)/(F1_full − F1_prefix)` only when the denominator is positive and stable (lower bound of the [E9](E9-thresholds.md) paired interval above zero). Otherwise omit with a reason.

## E10-D2. Optional diagnostic

If resources permit, generate 100 examples per language with fictional entities, distractors, two or three linked facts and a unique answer. Vary lengths and positions. Freeze seeds; verify facts fall in different fragments under the tested tokenizer.

## Acceptance

Unregistered context stays intact. Missing question in a registered example is counted as an error. All prompts include the question. Two answers, one exact and one with zero token overlap → EM and token F1 both 0.5 under binary EM and token F1. Equal full and prefix F1 → no Recovery. Include both languages and label single-pass examples.
