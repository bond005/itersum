"""F1: assemble the HF Datasets commit for the distillation corpora.

Saves each model's labeled corpus as a datasets.Dataset (text/p/split/label)
into the repo folder and (re)writes the dataset card with the recommended
YAML metadata. The folder is ready for `huggingface-cli upload`.

Usage:
    python scripts/f1_make_dataset.py --model readability_ru \
        --labels data/f1-corpora/ru/readability_ru.labels.jsonl \
        --out-dir data/f1-corpora/hf/ru \
        [--seed 42] [--write-card]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scorers"))

from train.hf_export import build_hf_dataset  # noqa: E402

REPO_NAME = "bond005/itersum-f1-ru"

_CARD = """---
annotations_creators:
- machine-generated
language:
- ru
license: cc-by-sa-4.0
pretty_name: itersum F1 scorer-distillation corpora (Russian)
size_categories:
- 100K<n<1M
source_datasets:
- extended|wikimedia/wikipedia
task_categories:
- text-classification
task_ids:
- acceptability-classification
- readability-classification
---

# itersum-f1-ru

## Dataset Description

### Dataset Summary

itersum-f1-ru holds Russian sentence corpora for distilling the quality
scorers of the [itersum](https://github.com/bond005/itersum) hierarchical
summarizer into lightweight spaCy pipelines. Each sentence carries a hard
binary label sampled from a teacher's positive-class probability: a Russian
acceptability classifier for grammar and a feature-based readability proxy.
The labels are machine-generated. No human ratings and no LLM-judge scores
enter the data.

### Languages

Russian (`ru`).

### Licensing Information

CC BY-SA 4.0. The Wikipedia-derived sentences inherit the share-alike clause
of their source, and redistributed derivatives keep the same license.

## Dataset Structure

### Configurations

Two configurations. `grammar_ru` uses the labels
`ungrammatical`/`grammatical` and `readability_ru` uses
`unreadable`/`readable`. The table lists the teacher, the sentence count and
the positive-label share for each configuration.

### Data Fields

- `text` (string): the sentence.
- `p` (float32): the teacher's positive-class probability. Diagnostic only.
  Training uses the hard label.
- `split` (string): `train`, `calibration` or `acceptance`. The assignment is
  a deterministic hash of the sentence text with a per-model salt. The three
  groups receive 80/10/10 of the rows.
- `label` (ClassLabel): the hard label, `round(Bernoulli(p))` with seed 42.

### Data Splits

The `split` column carries the assignment. The three groups are disjoint by
construction of the hash.

## Dataset Creation

### Curation Rationale

itersum scores candidate summaries with grammar and readability models
(design §7.4). Those transformer models are too large to ship with the
library, so the project distills them into spaCy TextCategorizer pipelines.
spaCy accepts hard 0/1 labels only, so each sentence receives a Bernoulli
sample of the teacher probability instead of the soft score. The
full protocol is in `specifications/F1-distillation.md` of the itersum
repository.

### Source Data

Each configuration mixes three sources so that the teacher's positive share
lands in the 20–80% window:

- 160,000 sentences from Russian Wikipedia articles, extracted with the
  developer's sentence pipeline from the `wikimedia/wikipedia` dump. The
  dump revision is recorded in the itersum repository.
- 60,000 sentences from LLM-written summaries (`bond005/meno-lite-0.2` at
  commit `d2ae961`, generated October 2026. The generation settings were not
  recorded in the source file).
- Synthetic sentences from `scorers/train/synthetic.py`: agreement breaks and
  their grammatical controls for grammar (20 sentences), and word salads,
  giant concatenated sentences and clean short sentences for readability (12,000
  sentences).

### Annotations

- `grammar_ru`: `s-nlp/ruRoberta-large-RuCoLa-v1`, positive class `acceptable`,
  matched against the model's `id2label` by exact equality. The RuCoLA license
  evidence (Apache-2.0 repository) is recorded in
  `reports/F1-distillation.md`, which also notes that the copyright of sentence
  texts from linguistic publications stays with the original publishers.
  RuCoLA sentences are never redistributed.
- `readability_ru`: the D3 proxy (mean sentence length, long-word share,
  lexical diversity), clipped to [0, 1]. No neural teacher.

### Personal and Sensitive Information

The corpus contains no personal data by construction: Wikipedia article text,
model-written summaries and synthetic sentences.

## Considerations for Using the Data

### Discussion of Biases

The labels carry the teachers' biases. RuCoLA was trained on expert-written
and machine-generated acceptability judgments. Grammatical but rare
constructions will be scored below their true quality. The readability proxy
penalizes long sentences by design. The LLM-summary sentences inherit the
generator's style. The generator is weak on purpose, so that the
readability tail is covered.

### Other Known Limitations

- Near-duplicate sentences can land in different splits because the split
  assignment is a hash of the text.
- The labels are stochastic: a second Bernoulli draw with a different seed
  will differ.
- The Wikipedia provenance is recorded in the itersum repository, not
  duplicated here.

## Additional Information

### Citation Information

No paper describes this corpus. Cite the itersum repository:

```bibtex
@misc{{itersum2026,
    title = {{itersum: hierarchical summarization for small LLMs}},
    howpublished = {{\\url{{https://github.com/bond005/itersum}}}},
    year = {{2026}},
}}
```

### Contributions

Built by the itersum developer with the pipeline in `scripts/f1_build_ru.py`,
`scripts/f1_label.py` and `scripts/f1_make_dataset.py`.

## Configs

| config | teacher | positive class | sentences | label seed | positive share |
|---|---|---|---|---|---|
{config_table}
"""


def card_table(entries: list[dict[str, str]]) -> str:
    rows = []
    for entry in entries:
        rows.append(
            "| {model} | {teacher} | {positive} | {sentences} | {seed} | {share} |".format(**entry)
        )
    return "\n".join(rows)


def write_card(out_dir: Path, entries: list[dict[str, str]], label_names: str) -> None:
    card = _CARD.format(config_table=card_table(entries), label_names=label_names)
    (out_dir / "README.md").write_text(card, encoding="utf-8")


def collect_card_entries(labels_dir: Path, seed: int) -> list[dict[str, str]]:
    """Записи карточки для всех моделей, чьи файлы меток найдены."""
    entries: list[dict[str, str]] = []
    for model in ("grammar_ru", "readability_ru"):
        path = labels_dir / f"{model}.labels.jsonl"
        if not path.exists():
            continue
        records = load_labels(str(path))
        share = sum(record["label"] for record in records) / len(records)
        entries.append(
            {
                "model": model,
                "teacher": (
                    "RuCoLa (grammar)"
                    if model == "grammar_ru"
                    else "RU proxy (readability)"
                ),
                "positive": "acceptable" if model == "grammar_ru" else "readable",
                "sentences": str(len(records)),
                "seed": str(seed),
                "share": f"{share:.3f}",
            }
        )
    return entries


def load_labels(path: str) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        records.append(json.loads(line))
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--labels", required=True, help="labels JSONL from f1_label.py")
    parser.add_argument("--out-dir", default="data/f1-corpora/hf/ru")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--write-card", action="store_true", help="(re)write the dataset card")
    parser.add_argument("--push", action="store_true", help="push the config to the Hub")
    args = parser.parse_args()

    records = load_labels(args.labels)
    dataset = build_hf_dataset(records, args.model, seed=args.seed)
    model_dir = Path(args.out_dir) / args.model
    dataset.save_to_disk(str(model_dir))
    digest = hashlib.sha256(
        json.dumps([record["text"] for record in records], ensure_ascii=False).encode()
    ).hexdigest()
    print(f"{args.model}: {len(records)} rows -> {model_dir} (text-sha {digest[:16]}…)")
    if args.push:
        # datasets ≥ 4.x: push_to_hub — сервер генерирует parquet и
        # dataset_info с ClassLabel-фичами (скрипты загрузки не поддерживаются).
        dataset.push_to_hub(
            repo_id=REPO_NAME,
            config_name=args.model,
            commit_message=f"add {args.model}: {len(records)} sentences",
            max_shard_size="100MB",
        )
        print(f"pushed config {args.model} to {REPO_NAME}")

    if args.write_card:
        entries = collect_card_entries(Path("data/f1-corpora/ru"), args.seed)
        if not entries:
            raise SystemExit("no *.labels.jsonl found — label the corpora first")
        write_card(
            Path(args.out_dir),
            entries,
            label_names="ungrammatical/grammatical (grammar), unreadable/readable (readability)",
        )
        print(f"card: {Path(args.out_dir) / 'README.md'} (repo {REPO_NAME})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
