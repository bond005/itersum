---
pretty_name: Text pairs for selecting BERTScore encoders and layers in English and Russian
language:
- en
- ru
license: cc-by-sa-4.0
annotations_creators:
- machine-generated
size_categories:
- 1K<n<10K
source_datasets:
- extended|merionum/ru_paraphraser
- extended|concretejungles/cola-paraphrased
task_categories:
- sentence-similarity
task_ids:
- semantic-similarity-scoring
tags:
- bertscore
- metric-evaluation
- paraphrase
configs:
- config_name: ru
  data_files:
  - split: selection
    path: ru/selection-*.parquet
  - split: holdout
    path: ru/holdout-*.parquet
- config_name: en
  data_files:
  - split: selection
    path: en/selection-*.parquet
  - split: holdout
    path: en/holdout-*.parquet
- config_name: ru_long
  default: true
  data_files:
  - split: selection
    path: ru_long/selection-*.parquet
  - split: holdout
    path: ru_long/holdout-*.parquet
- config_name: en_long
  data_files:
  - split: selection
    path: en_long/selection-*.parquet
  - split: holdout
    path: en_long/holdout-*.parquet
- config_name: ru_mtrag
  data_files:
  - split: selection
    path: ru_mtrag/selection-*.parquet
  - split: holdout
    path: ru_mtrag/holdout-*.parquet
- config_name: en_mtrag
  data_files:
  - split: selection
    path: en_mtrag/selection-*.parquet
  - split: holdout
    path: en_mtrag/holdout-*.parquet
---

# Choosing a BERTScore encoder and layer for long answers

[По-русски](README_ru.md)

We want to make [BERTScore](https://openreview.net/forum?id=SkeHuCVFDr) useful again for evaluating answers from modern language models. Consider two answers that agree for the first 600 tokens. One finishes the explanation. The other drifts into a different topic. A metric that stops at token 512 cannot tell them apart. A metric that reads every token in separate windows can see the ending, but its encoder may miss how the ending relates to the beginning.

Our hypothesis is that **the choice of encoder, layer and context length can improve agreement with a reader's assessment of a long answer against a reference**. We test it by changing the context available to the same encoder while keeping every token in the comparison. For long answers, Mistral-Small-4 and GLM-5.3-Flash serve as proxies for readers. We have no human ratings for these pairs.

The dataset lets you choose a configuration for your language and text length. Each of the 1,782 rows contains `reference`, `candidate` and `q_mistral` (a direct rating from 0 to 1). `doc_id` groups candidates for the same reference and `cand_id` identifies the way the candidate was made. Every row has a rating. The language and task are specified by the configuration.

| Configuration | Texts | `selection` | `holdout` |
| --- | --- | ---: | ---: |
| `en_long` | English answers | 72 | 96 |
| `ru_long` | Russian answers | 72 | 96 |
| `en` | English sentences | 120 | 120 |
| `ru` | Russian headlines | 180 | 180 |
| `en_mtrag` | English conversational answers with supplied passages | 279 | 144 |
| `ru_mtrag` | The same tasks translated into Russian | 279 | 144 |

For `en_long` and `ru_long` use **`quality`**, the mean of `q_mistral` and `q_glm`. Each judge's value is its median of three ratings divided by 10. The four other configurations use `q_mistral` alone, a single Mistral score divided by 10. The long-answer split changed from v2.0. Pin your revision when comparing results.

## Automatic selection without model downloads

Each split comes with raw BERTScore F1 scores for 120 configurations per pair. The [score files](https://huggingface.co/datasets/bond005/bertscore-text-pairs/tree/v3.0) are named `<config>_scores.csv`. Install `datasets`, `huggingface_hub` and `pandas`. The code chooses the configuration with the highest Pearson correlation between F1 and the target rating on `selection` and evaluates that winner on `holdout`. Set `config` to any of the six names above.

```python
from datasets import load_dataset
from huggingface_hub import hf_hub_download
import pandas as pd

repo = "bond005/bertscore-text-pairs"
config = "ru_long"
data = load_dataset(repo, config, revision="v3.0")
path = hf_hub_download(repo, f"{config}_scores.csv", repo_type="dataset", revision="v3.0")
scores = pd.read_csv(path)
label = "quality" if config.endswith("_long") else "q_mistral"
scores = scores[~(scores.model.isin(["gte", "bge"]) & (scores.limit == 512))]

def agreement(split, configs):
    target = data[split].to_pandas().set_index(["doc_id", "cand_id"])[label]
    wide = configs.pivot(index=["doc_id", "cand_id"],
                         columns=["model", "layer", "limit"], values="f1")
    aligned = wide.loc[target.index]
    assert not aligned.isna().any().any()
    return aligned.corrwith(target, method="pearson").dropna()

ranking = agreement("selection", scores)
model, layer, limit = ranking.idxmax()
winner = scores.query("model == @model and layer == @layer and limit == @limit")
print(model, layer, limit, ranking.max(), agreement("holdout", winner).iloc[0])
```

To add an encoder, compute raw BERTScore F1 for each pair and layer. Append one row per result to the local score table with `doc_id,cand_id,model,layer,limit,f1`. Use a distinct model identifier, the same settings on both splits and complete coverage for your chosen language. Keep the original token order, exclude special tokens from the means and use uniform weights. If a configuration has constant scores its correlation is undefined. The example drops it and resolves ties in column order.

## How we built the long pairs

We wrote 56 questions per language about science, engineering, culture and everyday life. For each question, [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) wrote a detailed reference answer, then rewrote it in different words with instructions to preserve the facts, examples and order (temperature 0.65, initial seed 42, thinking off). Questions are listed in [questions.csv](https://huggingface.co/datasets/bond005/bertscore-text-pairs/blob/main/questions.csv). All 24 questions per language from version 2.0 are used for selection. We reserved 32 new questions per language for holdout. Each question has three candidates:

- `rewrite`: the complete rewrite.
- `partial`: the beginning of the rewrite up to a sentence boundary at about 63% of its tokens, retaining at least 615 tokens.
- `tail_swap`: the same beginning followed by an ending from another rewrite. For selection we shifted endings cyclically within each original split. Holdout uses mutually swapped endings between adjacent questions (24 with 25, 26 with 27, etc.).

Both sides contain 616–1567 GTE tokens including special tokens. The three candidates for a reference have identical first 512 content tokens. A prefix-only evaluation must give them identical scores. The two context settings below retain the full texts.

## Answers from MTRAGEval Subtask B

We followed the [Subtask B](https://aclanthology.org/2026.semeval-1.447/) setup: each generator received a conversation ending in a user question and the supplied passages, with the reference answer withheld. Long inputs can yield short answers, so these pairs have separate configurations.

Selection uses 93 MTRAG training tasks from 46 conversations with existing machine translations. Holdout uses 48 separate MTRAG-UN conversations, 12 each for answerable, partially answerable, unanswerable and underspecified questions. The official leaderboard excluded the last category. We sorted by SHA-256 of the task ID and took the first 12 in each class with fewer than 9,500 characters across turns and passages. Qwen3-8B translated the histories, passages and targets separately. Translations have no human validation. See [mtrag_tasks.csv](https://huggingface.co/datasets/bond005/bertscore-text-pairs/blob/main/mtrag_tasks.csv) for IBM IDs, question types and translation provenance.

We generated answers independently in each language with Qwen3-8B, [Meno-Lite 0.1 IQ3_M](https://huggingface.co/bond005/meno-lite-0.1-gguf) and [Gemma 4 E4B-it Q3_K_M](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF). Compare candidates within `doc_id`. For uncertainty estimates, group turns by the conversation ID before `<::>`. Translations of a task are dependent observations.

Mistral-Small-4 saw only the reference and candidate. We asked it to account for omissions and unsupported additions and accept equivalent paraphrases and refusals. This measures reference agreement. It does not measure grounding in the passages or reproduce the official leaderboard.

Check unanswerable and underspecified questions separately: matching refusals can inflate overall agreement.

All 282 task-language groups yielded three distinct answers. The judge assigned at least two different scores in 247 groups and tied all three in 35. Eight of eleven possible ratings occurred. We kept repeated refusals on different questions and one English response to a Russian request (`e5c9c1af197c0c3c70762a7885d55752<::>7`). These are observed outputs. Questions or translations may have appeared in model training, so avoid using this sample to rank generators.

## How we built the short pairs

We used [CoLA paraphrases](https://huggingface.co/datasets/concretejungles/cola-paraphrased) for English and [ParaPhraser](https://huggingface.co/datasets/merionum/ru_paraphraser) for Russian. For each language and split we sampled 60 nonempty source pairs without replacement (Python `random.Random(42)`). In English we used `original_text` and its Qwen-generated rewrite `text` from rows with `label=1`. That label indicates grammatical acceptability. In Russian we used `text_1` and `text_2` from pairs marked as paraphrases (`class=1`).

Each original became a `reference` with two candidates: its own paraphrase (`para`) and the next pair's paraphrase in sampled order, wrapping around at the end (`unrel`). Russian also has 60 separately sampled non-paraphrases per split (`npara`, `class=-1`, seed 43). These can share words or a topic while differing in meaning. We excluded texts from `selection` when sampling `holdout` and verified zero exact text overlap across splits in either language. A candidate can occur twice within a split.

## Rating procedure

For all 336 long pairs we asked [Mistral-Small-4](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603) and GLM-5.3-Flash for three ratings each. Prompt 1 starts from the reference. Prompt 2 checks endings first and puts the candidate first. Prompt 3 compares the beginning, middle and end. Both judges assess completeness and accuracy of meaning, ignoring style and length alone. Neither sees the other ratings, generator, edit type or metric values. Temperature was 0, with reasoning off for Mistral and `reasoning_effort=low` for GLM. All 2,016 ratings are in [long_ratings.csv](https://huggingface.co/datasets/bond005/bertscore-text-pairs/blob/v3.0/long_ratings.csv). Prompt variations measure sensitivity to instructions. They are correlated observations from the same judge.

On fresh holdout pairs, Spearman correlation between judge medians was 0.915 for English and 0.935 for Russian. Quadratically weighted Cohen’s kappa was 0.822 and 0.821 respectively. Exact agreement was 39/96 and 38/96. The clearest systematic difference was on shortened answers: GLM scored them about 1.8 points lower on the ten-point scale. Both judges ranked the full rewrite above the swapped ending in all 64 holdout groups.

Short sentences retain a single Mistral rating from Ragas 0.4.4 `SimpleCriteriaScore`, whose template calls the texts summaries even when they are sentences. The MTRAGEval procedure is described above. Common scale anchors:

| Score | Interpretation |
| ---: | --- |
| 0 | Different content or a contradiction |
| 2 | Very little key information preserved |
| 5 | About half preserved accurately |
| 8 | Most preserved, with minor omissions |
| 10 | All preserved accurately, with no fabricated content |

### Checks on short pairs

The judge evaluates the same two texts as BERTScore without seeing the metric. We checked its behavior against the pair construction and a second evaluation method:

- Across both splits, the paraphrase scored above the unrelated candidate for **111 of 120 English references** and **116 of 120 Russian references**. The remaining 13 comparisons tied at zero. Russian `npara` pairs averaged 0.074 compared with 0.905 for `para`.
- On `holdout`, Spearman correlation with a separate GLM-5.3-Flash assessment of coverage and factual precision was **0.904 in English** (119 pairs) and **0.819 in Russian** (179 pairs). GLM used questions and claim checks instead of a single overall rating.

These checks support using the ratings to screen configurations for broad differences in meaning. They do not establish agreement with human readers. For example, the judge assigned 0 to “I wonder if you will come back tomorrow.” versus “I wonder whether you'll return tomorrow.” A human reader could reasonably treat them as equivalent.

## Encoder comparison

GTE (`Alibaba-NLP/gte-multilingual-base`) and BGE-M3 (`BAAI/bge-m3`) encode each text in one pass. For mBERT (`bert-base-multilingual-cased`), XLM-R (`FacebookAI/xlm-roberta-base`), MNLI (`FacebookAI/roberta-large-mnli`, EN) and RoSBERTa (`ai-forever/ru-en-RoSBERTa`, RU) we use 512-token windows overlapping by 50. For each shared token we keep the representation farther from a window boundary. Each token matches its maximum cosine similarity across the entire other text. Averaging over the candidate gives precision, over the reference gives recall. F1 is their harmonic mean. We use uniform weights and exclude special tokens from the means.

The primary search covers 84 encoder-layer combinations per language. Another 36 scores per pair measure the effect of restricting GTE and BGE-M3 to 512 tokens. Each cell shows the layer selected separately for that encoder on `selection` and its Pearson correlation on `holdout`.

| Config | GTE | BGE-M3 | mBERT | XLM-R | MNLI (EN) / RoSBERTa (RU) |
| --- | --- | --- | --- | --- | --- |
| `en_long` | L8 / .9341 | L1 / .8680 | L1 / .8786 | L1 / .8790 | L1 / .8656 |
| `ru_long` | L1 / .9257 | L24 / .8681 | L1 / .8796 | L1 / .8604 | L24 / .9244 |
| `en_mtrag` | L4 / .7263 | L2 / .6542 | L1 / .6372 | L1 / .6460 | L12 / .6955 |
| `ru_mtrag` | L7 / .7234 | L23 / .6538 | L4 / .6628 | L6 / .7120 | L24 / .7200 |
| `en` | L7 / .9069 | L24 / .9100 | L12 / .9007 | L1 / .8487 | L19 / .9034 |
| `ru` | L11 / .7882 | L24 / .7986 | L8 / .7540 | L5 / .7530 | L20 / .7900 |

On English long answers selection picked GTE L8. Restricting that layer to 512 tokens reduced correlation from 0.9341 to 0.8942. For Russian, selection picked RoSBERTa L24. The holdout difference between GTE L1 and RoSBERTa L24 was 0.0013, with a 95% interval of −0.0105 to 0.0131. GTE L1 at 512 scored 0.9253. Intervals are approximate: 2,000 paired bootstrap samples of 16 two-question groups linked by swapped endings, seed 42.

At previously recommended layers, MNLI L19 scored 0.8611 in English and RoSBERTa L20 scored 0.8789 in Russian. The English and Russian results were 0.7970 and 0.7924 for mBERT L9, 0.7536 and 0.7256 for mBERT L6, and 0.7639 and 0.7252 for XLM-R L6.

**Limitation:** much of the overall correlation reflects edit type. After subtracting each type’s mean separately from the metric and judge scores, holdout correlations were 0.175 for English GTE L8 and 0.282 for Russian RoSBERTa L24. Distinguishing answers of similar quality requires more evidence. Texts below 1,600 tokens do not test performance near 8,192.

## Recommendations

Select on examples close to your application and language. Pooling sentences and long answers can make differences between tasks drive the correlation. Record the dataset revision, model, layer and windowing strategy. Check the chosen configuration against fresh human ratings before deployment. If you change the selection rule after inspecting `holdout`, reserve fresh data for the final test.

## License and citation

The compilation and original annotations are licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Both short-pair source cards declare [MIT](https://spdx.org/licenses/MIT.html). Retain the source notices and cite the sources used. For BERTScore, cite [Zhang et al. (ICLR 2020)](https://openreview.net/forum?id=SkeHuCVFDr). For these data, cite the version you evaluated:

MTRAG and MTRAG-UN tasks: [IBM, revision e0970de](https://github.com/IBM/mt-rag-benchmark/tree/e0970de1b1207c2a9506adf238e6e1a22037e38a), [Apache 2.0](LICENSE-MTRAG.txt). We selected tasks and added Russian translations, generated answers and ratings. For these configurations also cite [MTRAGEval](https://aclanthology.org/2026.semeval-1.447/) and [MTRAG-UN](https://aclanthology.org/2026.findings-acl.503/). Our layer selection procedure builds on [Bruches, Baturova and Bondarenko (2025)](https://doi.org/10.15514/ISPRAS-2025-37%283%29-10).

```bibtex
@misc{bondarenko2027bertscorepairs,
  author = {Bondarenko, Ivan},
  title = {{bertscore-text-pairs}: Choosing a {BERTScore} Encoder and Layer for Long Answers},
  year = {2027},
  publisher = {Hugging Face},
  note = {Dataset, version 3.0},
  url = {https://huggingface.co/datasets/bond005/bertscore-text-pairs/tree/v3.0}
}
```
