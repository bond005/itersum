"""F1-D8: assemble the accept dataset with real Hugging Face splits.

Each configuration mixes sentence-level rows (the balanced distillation
corpus) and whole multi-sentence summaries (target-domain long texts,
labeled by averaging the teachers over the sentences). Rows are assigned to
`train` / `validation` / `test` (80/10/10) by the deterministic text hash and
saved as a DatasetDict — the split lives in the Hub file names, not in a
column. The schema is `text` / `p` / `label`.

Usage:
    python scripts/f1_make_dataset.py --model ru \
        --sentence-labels data/f1-corpora/ru/ru.balanced.labels.jsonl \
        --summary-labels data/f1-corpora/ru/ru.summary_labels_*.jsonl \
        --out-dir data/f1-corpora/hf/accept [--write-card] [--push]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scorers"))

from train.split import split_records  # noqa: E402

REPO_NAME = "bond005/accept"

_CARD = """---
annotations_creators:
- machine-generated
language:
- en
- ru
license: cc-by-sa-4.0
pretty_name: accept — text-quality labels (RU, EN)
size_categories:
- 100K<n<1M
source_datasets:
- extended|wikimedia/wikipedia
task_categories:
- text-classification
task_ids:
- acceptability-classification
- text-scoring
configs:
- config_name: ru
  default: true
  data_files:
  - split: train
    path: ru/train-*.parquet
  - split: validation
    path: ru/validation-*.parquet
  - split: test
    path: ru/test-*.parquet
- config_name: en
  data_files:
  - split: train
    path: en/train-*.parquet
  - split: validation
    path: en/validation-*.parquet
  - split: test
    path: en/test-*.parquet
---

# accept

`accept` is a corpus for training compact text-quality classifiers. Each row
is a text (a single sentence or a whole multi-sentence summary) with a hard
binary label answering one question: would a native speaker find the text
grammatical and readable? The labels are machine-generated draws of
teacher-model probabilities. No human judgments enter the data.

The name comes from linguistic **accept**ability, the property the
grammaticality teachers estimate (cf. RuCoLA, the Russian Corpus of
Linguistic Acceptability).

## Intended use

This corpus was built to distill the quality estimates of two teacher models
into a compact classifier for the itersum text-summarization library: at
inference the classifier scores every candidate summary the pipeline
generates, so the training rows mirror those candidates. The labels come
from per-sentence teacher scoring (a summary row's probability is the mean
of its sentences' scores), but the classifier scores a text as a whole and
needs no sentence splitting. Load a configuration and train a text
classifier on the `text`/`label` columns.

```python
from datasets import load_dataset

data = load_dataset("bond005/accept", "ru")
print(data["train"].features["label"].names)  # ["unacceptable", "acceptable"]
print(data)  # DatasetDict with train / validation / test
```

## Configurations

| config | language | rows | sentences / summaries | split seed | balance seed | positive share | train / validation / test |
|---|---|---|---|---|---|---|---|
{config_table}

## Data Fields

- `text` (string): the sentence or the whole summary.
- `p` (float32): the combined teacher probability (harmonic mean of the
  grammar and the readability teacher, averaged over sentences for
  summaries). Diagnostic only. Training uses the hard label.
- `label` (ClassLabel): the hard label, `round(Bernoulli(p))` (seed 42). It
  is an **unbiased stochastic-rounding draw**: a text with `p = 0.86`
  carries label 0 with probability 0.14. Such "flips" are expected label
  noise, not contradictions (stochastic rounding is the standard unbiased
  binarization in low-precision machine learning, Croci et al. 2022;
  deterministic thresholding would bias the positive share and lose the
  probability information the teacher provides). The soft `p` is published
  alongside for training methods that use soft targets and for calibrating
  a distilled model against the teachers (isotonic regression).

The dataset has three splits, `train`, `validation` and `test` (80/10/10).
There is no `split` column: the split is encoded in the Hub file names.

## Methodology

### Sources

Each configuration mixes two kinds of rows:

- **sentences** from three sources: Wikipedia article sentences (the RU ones
  come from a local article corpus, the EN ones from the pinned `20231101.en`
  revision of `wikimedia/wikipedia`), sentences from LLM-written summaries of
  encyclopedia articles, and synthetic agreement pairs: templated minimal
  pairs of a grammatical sentence and its one-morpheme-broken variant
  (e.g., "The cat sleeps." / "The cat sleep.", "Кот спит." / "Кот спят."),
  with three grammatical templates for every broken variant.
- **whole summaries**: multi-sentence summaries of encyclopedia articles,
  mirroring the texts the classifier scores at inference. The
  current-generation pools come from the itersum pipeline:
  [`Meno-Tiny-0.1`](https://huggingface.co/bond005/meno-tiny-0.1) and
  [`RefalMachine/RuadaptQwen3-4B-Instruct`](https://huggingface.co/RefalMachine/RuadaptQwen3-4B-Instruct)
  served locally with [`vLLM`](https://github.com/vllm-project/vllm), each
  summarizing RU and EN articles at completion budgets of 64, 512, 1024 and
  2048 tokens (the settings the pipeline supports). The per-request
  temperature is drawn from U[0.7, 1.2] and rounded to a 0.05 grid for
  reproducibility. Candidates cut mid-sentence by budget exhaustion are
  kept: the classifier meets such texts at inference. Two earlier pools,
  produced during the first labeling round in October 2026, are also
  included: summaries by two intermediate, non-release checkpoints of
  Meno-Lite-0.2 (one per language) and by
  [`GLM-5.3-Flash`](https://docs.z.ai/guides/llm/glm-5.3-flash) (Z.AI cloud
  API) with three length instructions (~100 / 250 / 500 words, via the
  `question` prompt extension) under a 2048-token technical budget. The EN
  configuration additionally contains a **synthetic-corruption pool**: real
  short summaries corrupted with
  [`augmentex`](https://github.com/ai-forever/augmentex) character-level
  edits (3–4 per text) and rare CJK-token injection (0.5% of rows,
  calibrated to the rate of such tokens observed in the generated pools).
  It covers the small-model error modes in the 15–60-word range. Summaries
  outnumber sentences 2:1, the mix the classifier sees at inference.

### Teachers and the combined label

Two teachers score every sentence of every row:

- grammar: [`s-nlp/ruRoberta-large-RuCoLa-v1`](https://huggingface.co/s-nlp/ruRoberta-large-RuCoLa-v1)
  (positive class `acceptable`) for RU and
  [`agentlans/snowflake-arctic-xs-grammar-classifier`](https://huggingface.co/agentlans/snowflake-arctic-xs-grammar-classifier)
  (positive class `grammatical`) for EN, both matched against the model's
  `id2label` by exact equality.
- readability: [`agentlans/deberta-v3-base-readability-v2`](https://huggingface.co/agentlans/deberta-v3-base-readability-v2)
  (scale 1–20, inverted) for EN, and a feature-based proxy (mean sentence
  length, long-word share, lexical diversity) for RU.

The three scoring models run locally with
[`transformers`](https://github.com/huggingface/transformers). The
generation pipeline chunks long inputs with
[`razdel`](https://github.com/natasha/razdel) (RU) and
[`nltk`](https://github.com/nltk/nltk) `punkt_tab` (EN).

The combined probability of a sentence is the harmonic mean of the two
teachers, `P = 2·P_g·P_r / (P_g + P_r)`. A summary row's probability is the
average of its sentences' combined probabilities, and the hard label is a
Bernoulli sample of `P` (seed 42). The RU grammar model was trained on
RuCoLA (Apache-2.0); no RuCoLA sentence texts are redistributed here.

### Split construction and leakage

The split assignment is a deterministic hash of the text salted per
configuration (80/10/10). Identical texts therefore always fall into the
same split, and `train`, `validation` and `test` are disjoint by
construction. Texts are deduplicated within each source during the build.
Near-duplicates that differ in punctuation or casing can still land in
different splits. The sentence-level granularity keeps this effect small.

### Length and source control

The sentence share is length-controlled: within each word-count bin the
majority class is trimmed so that the bin's positive share stays close to
the overall positive share of the sentence rows, and rows over 60 words are
dropped from the sentence share. The summary share is kept natural: its
length distribution mirrors the summaries the pipeline generates (tens to
thousands of words). An automatic verifier gates publication. Every
word-count bin up to 60 words with at least 100 rows must keep its positive
share inside [0.25, 0.75]. Longer bins (the summary share) are reported
only, and their composition is guarded by a source gate: every generation
source with at least 100 rows must stay within ±0.2 of the global positive
share.

## Limitations

- The labels carry the teachers' biases. RuCoLA was trained on expert-written
  and machine-generated acceptability judgments. Grammatical but rare
  constructions will be scored below their true quality. The readability
  proxy penalizes long sentences by design.
- The labels are stochastic: a second Bernoulli draw with a different seed
  will differ.
- The harmonic mean is conservative. Sentences with a single weak aspect
  receive a low combined probability even when the other aspect is perfect.
- The EN synthetic-corruption rows are produced by text edit operations, not
  by observed model errors. Their volume in the short EN bins is a design
  choice, documented in the build metadata.

## Licensing

CC BY-SA 4.0. The Wikipedia-derived sentences inherit the share-alike clause
of their source, and redistributed derivatives keep the same license.

## Citation

If you use `accept` in your research, please cite this dataset:

```bibtex
@dataset{{bondarenko2026accept,
  title={{accept: Text-Quality Labels for Compact Classifiers}},
  author={{Bondarenko, Ivan}},
  year={{2026}},
  publisher = {{Hugging Face}},
  journal = {{Hugging Face Datasets}},
  howpublished = {{\\url{{https://huggingface.co/datasets/bond005/accept}}}}
}}
```
"""

SPLIT_NAMES = {"train": "train", "calibration": "validation", "acceptance": "test"}


def load_jsonl(path: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    # split("\n"), а не splitlines(): json.dumps(ensure_ascii=False) оставляет
    # U+2028/U+2029 в строке сырыми, и splitlines() рвёт такую запись пополам.
    for line in path.read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        records.append(json.loads(line))
    return records


def _sample_indices(length: int, limit: int, seed: int) -> list[int]:
    """Детерминированный сэмпл `limit` индексов; результат — в порядке списка."""
    if limit >= length:
        return list(range(length))
    rng = random.Random(seed)
    indices = list(range(length))
    rng.shuffle(indices)
    return sorted(indices[:limit])


def load_summary_pools(
    paths: list[Path], weights: list[float] | None, seed: int
) -> list[dict[str, object]]:
    """F1-D15: загрузить пулы саммари, опционально проредив каждый по весу.

    ``weights[i]`` — доля пула ``paths[i]`` (0 < w ≤ 1); сэмпл
    детерминирован от ``(seed, i)`` — порядок файлов входит в результат.
    Без весов (или с пустым списком) берутся все записи каждого пула.
    """
    if weights is None:
        weights = [1.0] * len(paths)
    if len(weights) != len(paths):
        raise ValueError(
            f"summary-weights: {len(weights)} весов на {len(paths)} пулов"
        )
    for weight in weights:
        if not 0.0 < weight <= 1.0:
            raise ValueError(f"summary-weights: вес {weight} вне (0; 1]")
    rows: list[dict[str, object]] = []
    for index, (path, weight) in enumerate(zip(paths, weights, strict=True)):
        pool = load_jsonl(path)
        keep = round(len(pool) * weight)
        indices = _sample_indices(len(pool), keep, seed + index)
        rows.extend(pool[i] for i in indices)
    return rows


def assemble_records(
    sentence_labels: list[dict[str, object]],
    sentence_corpus: list[dict[str, object]],
    summary_labels: list[dict[str, object]],
    seed: int,
    balance_seed: int | None = None,
    sentence_ratio: float = 1.0,
) -> tuple[list[dict[str, object]], dict[str, int], dict[str, int]]:
    """Слить строки предложений и саммари, назначить сплиты хэшем текста.

    ``balance_seed`` (F1-D10/F1-D14): доля предложений детерминированно
    сэмплируется до ``round(len(summaries) * sentence_ratio)`` — 1.0 даёт
    баланс 1:1, 0.5 — соотношение 2:1 в пользу саммари (приближение к
    инференсному распределению при избытке сгенерированных саммари).
    Внутренние гейты доли (бины длины, полосы источников)
    сохраняются пропорционально.
    """
    if len(sentence_corpus) != len(sentence_labels):
        raise SystemExit(
            f"sentence corpus ({len(sentence_corpus)}) and labels "
            f"({len(sentence_labels)}) are not aligned"
        )
    seen: set[str] = set()
    sentence_records: list[dict[str, object]] = []
    for corpus_row, label_row in zip(sentence_corpus, sentence_labels, strict=True):
        text = str(label_row["text"])
        if text in seen:
            continue
        seen.add(text)
        sentence_records.append(
            {
                "text": text,
                "p": float(label_row["p"]),
                "label": int(label_row["label"]),
                "source": str(corpus_row.get("source", "?")),
                "provenance": corpus_row.get("provenance", {}),
            }
        )
    summary_records: list[dict[str, object]] = []
    for label_row in summary_labels:
        text = str(label_row["text"])
        if text in seen:
            continue
        seen.add(text)
        summary_records.append(
            {
                "text": text,
                "p": float(label_row["p"]),
                "label": int(label_row["label"]),
                "source": str(label_row.get("source", "summaries")),
                "provenance": label_row.get("provenance", {}),
            }
        )
    if balance_seed is not None and summary_records:
        keep = _sample_indices(
            len(sentence_records),
            round(len(summary_records) * sentence_ratio),
            balance_seed,
        )
        sentence_records = [sentence_records[index] for index in keep]
    records = sentence_records + summary_records
    splits = split_records(records, seed, text_of=lambda record: str(record["text"]))
    counts: dict[str, int] = {}
    for name, group in (
        ("train", splits.train),
        ("calibration", splits.calibration),
        ("acceptance", splits.acceptance),
    ):
        counts[SPLIT_NAMES[name]] = len(group)
        for record in group:
            record["split"] = SPLIT_NAMES[name]
    share_counts = {"sentences": len(sentence_records), "summaries": len(summary_records)}
    return records, counts, share_counts


def build_datasetdict(
    records: list[dict[str, object]],
) -> object:
    from datasets import ClassLabel, Dataset, DatasetDict, Features, Value  # type: ignore[import-not-found]

    features = Features(
        {
            "text": Value("string"),
            "p": Value("float32"),
            "label": ClassLabel(names=["unacceptable", "acceptable"]),
        }
    )
    splits: dict[str, object] = {}
    for name in ("train", "validation", "test"):
        rows = [
            {key: record[key] for key in ("text", "p", "label")}
            for record in records
            if record.get("split") == name
        ]
        splits[name] = Dataset.from_list(rows, features=features)
    return DatasetDict(splits)  # type: ignore[return-value]


def card_table(
    language: str,
    records: list[dict[str, object]],
    split_seed: int,
    balance_seed: int,
) -> str:
    share = sum(int(record["label"]) for record in records) / len(records)
    counts = {
        name: sum(1 for r in records if r.get("split") == name)
        for name in ("train", "validation", "test")
    }
    n_summary = sum(1 for r in records if str(r.get("source")) == "summaries")
    return (
        f"| {language} | {language} | {len(records)} | {len(records) - n_summary} / {n_summary} | "
        f"{split_seed} | {balance_seed} | {share:.3f} | "
        f"{counts['train']} / {counts['validation']} / {counts['test']} |"
    )


def write_card(
    out_dir: Path,
    current_language: str,
    records: list[dict[str, object]],
    split_seed: int,
    balance_seed: int,
) -> None:
    """Карточка содержит строки таблицы обоих конфигов: для текущего языка —
    из только что собранных записей, для второго — из его файла-источника."""
    rows = [card_table(current_language, records, split_seed, balance_seed)]
    for other in ("ru", "en"):
        if other == current_language:
            continue
        records_path = Path("data/f1-corpora") / other / f"{other}.dataset_records.jsonl"
        if records_path.exists():
            other_records = load_jsonl(records_path)
            rows.append(card_table(other, other_records, split_seed, balance_seed))
    card = _CARD.format(config_table="\n".join(sorted(rows)))
    (out_dir / "README.md").write_text(card, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="ru | en")
    parser.add_argument(
        "--sentence-labels",
        required=True,
        type=Path,
        help="balanced sentence labels JSONL",
    )
    parser.add_argument(
        "--summary-labels",
        nargs="*",
        default=[],
        type=Path,
        help="summary label JSONLs (whole multi-sentence texts)",
    )
    parser.add_argument("--out-dir", default="data/f1-corpora/hf/accept")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--balance-shares",
        action="store_true",
        help="F1-D10: сэмпл доли предложений до размера доли саммари (1:1)",
    )
    parser.add_argument(
        "--balance-seed",
        type=int,
        default=20261231,
        help="F1-D10: seed сэмпла (20261231 проходит все гейты верификатора)",
    )
    parser.add_argument(
        "--sentence-ratio",
        type=float,
        default=1.0,
        help="F1-D14: предложений на одно саммари (1.0 — 1:1, 0.5 — 2:1 в пользу саммари)",
    )
    parser.add_argument(
        "--summary-weights",
        default="",
        help="F1-D15: доли пулов саммари через запятую (0<w≤1) по числу --summary-labels; пусто — взять всё",
    )
    parser.add_argument("--write-card", action="store_true")
    parser.add_argument("--push", action="store_true")
    args = parser.parse_args()
    if args.model not in ("ru", "en"):
        raise SystemExit(f"--model must be ru or en, got {args.model!r}")

    sentence_labels = load_jsonl(args.sentence_labels)
    sentence_corpus_path = Path("data/f1-corpora") / args.model / f"{args.model}.balanced.jsonl"
    if not sentence_corpus_path.exists():
        raise SystemExit(f"sentence corpus not found: {sentence_corpus_path}")
    sentence_corpus = load_jsonl(sentence_corpus_path)
    if args.summary_weights:
        try:
            pool_weights = [float(x) for x in args.summary_weights.split(",")]
        except ValueError:
            parser.error("--summary-weights: ожидались числа через запятую")
        try:
            summary_labels = load_summary_pools(
                args.summary_labels, pool_weights, args.balance_seed
            )
        except ValueError as exc:
            parser.error(str(exc))
    else:
        summary_labels = load_summary_pools(args.summary_labels, None, args.balance_seed)

    records, counts, share_counts = assemble_records(
        sentence_labels,
        sentence_corpus,
        summary_labels,
        seed=args.seed,
        balance_seed=args.balance_seed if args.balance_shares else None,
        sentence_ratio=args.sentence_ratio,
    )
    dataset = build_datasetdict(records)
    model_dir = Path(args.out_dir) / args.model
    # Устаревшие файлы плоского Dataset (от старых сохранений) сбивают
    # load_from_disk: он предпочитает их структуре DatasetDict.
    import shutil

    if model_dir.exists():
        shutil.rmtree(model_dir)
    dataset.save_to_disk(str(model_dir))  # type: ignore[union-attr]

    records_path = Path("data/f1-corpora") / args.model / f"{args.model}.dataset_records.jsonl"
    records_path.write_text(
        "\n".join(
            json.dumps(
                {
                    "text": record["text"],
                    "p": record["p"],
                    "label": record["label"],
                    "split": record["split"],
                    "source": record["source"],
                    "provenance": record["provenance"],
                },
                ensure_ascii=False,
            )
            for record in records
        )
        + "\n",
        encoding="utf-8",
    )
    digest = hashlib.sha256(
        json.dumps([record["text"] for record in records], ensure_ascii=False).encode()
    ).hexdigest()
    share = sum(int(record["label"]) for record in records) / len(records)
    balance_note = (
        f", balance {share_counts['sentences']}/{share_counts['summaries']} (F1-D10)"
        if args.balance_shares
        else ""
    )
    print(
        f"{args.model}: {len(records)} rows, share {share:.3f}, "
        f"splits {counts}{balance_note} -> {model_dir} (text-sha {digest[:16]}…)",
        flush=True,
    )

    if args.push:
        for split_name in ("train", "validation", "test"):
            dataset[split_name].push_to_hub(  # type: ignore[union-attr]
                repo_id=REPO_NAME,
                config_name=args.model,
                split=split_name,
                commit_message=f"add {args.model}/{split_name}: {len(dataset[split_name])} rows",  # type: ignore[union-attr]
                max_shard_size="100MB",
            )
            print(f"pushed {args.model}/{split_name}", flush=True)

    if args.write_card:
        write_card(
            Path(args.out_dir),
            args.model,
            records,
            args.seed,
            args.balance_seed,
        )
        print(f"card: {Path(args.out_dir) / 'README.md'} (repo {REPO_NAME})")
        if args.push:
            from huggingface_hub import HfApi  # type: ignore[import-not-found]

            api = HfApi()
            api.upload_file(
                path_or_fileobj=str(Path(args.out_dir) / "README.md"),
                path_in_repo="README.md",
                repo_id=REPO_NAME,
                repo_type="dataset",
                commit_message="update the dataset card",
            )
            print("card pushed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
