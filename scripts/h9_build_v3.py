#!/usr/bin/env python3
"""H9-D8 (v3): построить датасет структурно сопоставимых пар.

Три домена:
1. **Пары предложений** — из v2 (ru_paraphraser, cola, QQP, PAWS).
2. **Пары коротких саммари** — короткие человеческие эталоны Gazeta (MIT) и
   Multi-News (research use) + кандидаты той же гранулярности.
3. **Пары «длинный–длинный»** — обе стороны ≥600 GTE-токенов:
   EN — GovReport (человеческие резюме); RU — Qwen3-8B подробные резюме.

Кандидаты: `r` (сам R), `paraphrase`, `partial` (60% предложений R),
`perturb` (замена имён/чисел + отрицание), `alt` (резюме D от Qwen с другим
промптом), `fabricated` (R другого документа).

Разбиение выборка/контроль 30/10 по документам до разметки.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

from itersum.evaluation.gte import load_gte_encoder
from itersum.evaluation.h9_pairs import (
    RANDOM_SEED,
    build_negate,
    build_swap_name,
    build_swap_number,
)
from itersum.evaluation.h9_pairs import sentences as split_sentences
from itersum.evaluation.windows import safe_token_count

QWEN_ENDPOINT = "http://127.0.0.1:18213/v1"
QWEN_MODEL = "qwen3-8b"
GOV_REPORT_MIN_TOKENS = 600
GAZETA_MIN_LONG_TOKENS = 2000
SHORT_REF_MAX_TOKENS = 512

_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# -- Qwen generation -------------------------------------------------------


def qwen_generate(client: Any, prompt: str) -> str:
    import openai

    for attempt in range(5):
        try:
            response = client.chat.completions.create(
                model=QWEN_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.4,
                seed=RANDOM_SEED,
                max_tokens=2048,
            )
            content = response.choices[0].message.content
            if isinstance(content, str) and content.strip():
                return content.strip()
        except openai.OpenAIError:
            pass
        import time

        time.sleep(2.0**attempt)
    raise RuntimeError("qwen generation failed after 5 attempts")


PARAPHRASE_PROMPTS = {
    "ru": (
        "Перефразируй следующий текст, сохранив ВСЕ факты, числа, имена и "
        "общий смысл, но изменив формулировки и порядок слов. Длина ответа "
        "должна быть примерно равна длине исходного текста.\n\n{text}"
    ),
    "en": (
        "Paraphrase the following text, preserving ALL facts, numbers, names "
        "and the overall meaning, but changing the wording and word order. "
        "The response length should be approximately equal to the original.\n\n{text}"
    ),
}

SHORT_ALT_PROMPTS = {
    "ru": (
        "Напиши краткое резюме следующего текста в одном-двух предложениях.\n\n{text}"
    ),
    "en": (
        "Write a brief summary of the following text in one or two sentences.\n\n{text}"
    ),
}

LONG_REF_PROMPT_RU = (
    "Напиши подробное резюме следующего текста на 400-500 слов. "
    "Сохрани все ключевые факты, числа, имена и выводы.\n\n{text}"
)

LONG_ALT_PROMPTS = {
    "ru": (
        "Напиши развёрнутое резюме следующего текста на 350-450 слов, "
        "сфокусировавшись на наиболее важных результатах и выводах.\n\n{text}"
    ),
    "en": (
        "Write a detailed summary of the following text in 350-450 words, "
        "focusing on the most important findings and conclusions.\n\n{text}"
    ),
}


# -- builders ---------------------------------------------------------------


def build_partial(reference: str, lang: str) -> str:
    """Первые 60% предложений референса (H9-D8)."""
    parts = split_sentences(reference, lang)
    if len(parts) < 2:
        return reference
    keep = max(1, int(len(parts) * 0.6))
    return " ".join(parts[:keep])


def build_perturb(
    reference: str, lang: str, document: str, rng: random.Random
) -> str:
    """Замена имён/чисел + отрицание (H9-D8): высокое лексическое перекрытие,
    неверные факты."""
    text = build_swap_name(reference, lang, document, rng)
    text = build_swap_number(text, lang, rng)
    text = build_negate(text, lang)
    return text


# -- source loading ---------------------------------------------------------


def load_gazeta_docs(gazeta_path: Path, count: int) -> list[dict[str, str]]:
    rows = [
        json.loads(line)
        for line in gazeta_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rng = random.Random(RANDOM_SEED)
    chosen = rng.sample(rows, min(count, len(rows)))
    return [
        {
            "doc_id": f"gazeta-v3-{row['index']}",
            "document": row["text"],
            "reference": row["summary"],
            "lang": "ru",
            "source": "IlyaGusev/gazeta (MIT), E7-D1 frozen sample",
        }
        for row in chosen
    ]


def load_multinews_docs(
    src_path: Path, tgt_path: Path, count: int
) -> list[dict[str, str]]:
    src = src_path.read_text(encoding="utf-8").splitlines()
    tgt = tgt_path.read_text(encoding="utf-8").splitlines()
    rng = random.Random(RANDOM_SEED)
    indices = rng.sample(range(len(src)), min(count, len(src)))
    return [
        {
            "doc_id": f"multinews-v3-{index}",
            "document": src[index].replace("NEWLINE_CHAR", "\n").strip(),
            "reference": tgt[index].strip(),
            "lang": "en",
            "source": "alexfabbri/multi_news (research use only)",
        }
        for index in indices
    ]


def load_govreport_docs(parquet_path: Path, count: int) -> list[dict[str, str]]:
    import pandas as pd  # type: ignore[import-untyped]

    frame = pd.read_parquet(parquet_path)
    rng = random.Random(RANDOM_SEED)
    indices = rng.sample(range(len(frame)), min(count, len(frame)))
    docs = []
    for row_index in indices:
        row = frame.iloc[row_index]
        docs.append(
            {
                "doc_id": f"govreport-{row_index}",
                "document": str(row["source"]),
                "reference": str(row["target"]),
                "lang": "en",
                "source": "kmfoda/gov_report (research use only)",
            }
        )
    return docs


def sentence_pair_rows(pairs_files: list[Path]) -> list[dict[str, str]]:
    """Пары предложений из v2 (para/unrel/npara из датасетов парафраз)."""
    prefixes = ("rupara", "enpara", "quora", "ruparah", "enparah", "quorah")
    rows: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for path in pairs_files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if not any(row["doc_id"].startswith(prefix) for prefix in prefixes):
                continue
            key = (row["doc_id"], row["cand_id"])
            if key in seen:
                continue
            seen.add(key)
            split = "selection" if "selection" in str(path) else "holdout"
            rows.append(
                {
                    "doc_id": row["doc_id"],
                    "lang": row["lang"],
                    "cand_id": row["cand_id"],
                    "system": f"{row['cand_id']}@v2-reuse",
                    "document": "",  # пары предложений — без документа
                    "reference": row["reference"],
                    "candidate": row["candidate"],
                    "cand_sha256": row["cand_sha256"],
                    "doc_sha256": "",
                    "ref_sha256": row["ref_sha256"],
                    "split": split,
                    "domain": "sentence",
                    "source": "v2 paraphrase datasets (MIT/research use)",
                }
            )
    return rows


# -- main -------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gazeta", default="data/gazeta_sample.jsonl")
    parser.add_argument("--mn-src", default="/tmp/opencode/h9/mn/test.src.cleaned")
    parser.add_argument("--mn-tgt", default="/tmp/opencode/h9/mn/test.tgt")
    parser.add_argument("--govreport", default="/tmp/opencode/h9/gov_report_val.parquet")
    parser.add_argument("--v2-selection", default="data/h9-selection/pairs.jsonl")
    parser.add_argument("--v2-holdout", default="data/h9-holdout/pairs.jsonl")
    parser.add_argument("--output", default="data/h9-v3/pairs.jsonl")
    parser.add_argument("--short-docs", type=int, default=40)
    parser.add_argument("--long-docs", type=int, default=40)
    parser.add_argument("--manifest", default="data/h9-v3/pairs.meta.json")
    args = parser.parse_args()

    import openai

    qwen_client = openai.OpenAI(api_key="EMPTY", base_url=QWEN_ENDPOINT)
    encoder = load_gte_encoder(layer=0)
    tokenizer = encoder.tokenizer
    rng = random.Random(RANDOM_SEED)
    output_dir = Path(args.output).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    # -- 1. Пары предложений из v2 ------------------------------------------
    sentence_rows = sentence_pair_rows(
        [Path(args.v2_selection), Path(args.v2_holdout)]
    )
    print(f"sentence pairs from v2: {len(sentence_rows)}", flush=True)

    # -- 2. Короткие пары саммари ---------------------------------------------
    ru_short = load_gazeta_docs(Path(args.gazeta), args.short_docs)
    en_short = load_multinews_docs(
        Path(args.mn_src), Path(args.mn_tgt), args.short_docs
    )
    # -- 3. Длинные пары ------------------------------------------------------
    en_long = load_govreport_docs(Path(args.govreport), args.long_docs)
    # RU long: Qwen резюме статей Gazeta
    ru_long_docs = load_gazeta_docs(Path(args.gazeta), args.long_docs)
    print("generating RU long references (Qwen)...", flush=True)
    ru_long = []
    for doc in ru_long_docs:
        doc_tokens = safe_token_count(tokenizer, doc["document"])
        if doc_tokens < GAZETA_MIN_LONG_TOKENS:
            continue
        long_ref = qwen_generate(
            qwen_client, LONG_REF_PROMPT_RU.format(text=doc["document"][:12000])
        )
        ref_tokens = safe_token_count(tokenizer, long_ref)
        if ref_tokens < GOV_REPORT_MIN_TOKENS:
            continue
        ru_long.append(
            {
                "doc_id": doc["doc_id"],
                "document": doc["document"],
                "reference": long_ref,
                "lang": "ru",
                "source": "Qwen3-8B long summary of Gazeta (MIT doc, synthetic ref)",
            }
        )
        if len(ru_long) >= args.long_docs:
            break
    print(f"RU long refs generated: {len(ru_long)}", flush=True)

    # -- 4. Генерация кандидатов для доменов саммари --------------------------
    summary_rows: list[dict[str, Any]] = []

    def make_summary_pairs(
        docs: list[dict[str, str]], domain: str, long_scale: bool
    ) -> list[dict[str, Any]]:
        """Кандидаты для одного набора документов (H9-D8)."""
        pairs: list[dict[str, Any]] = []
        split_count = max(1, int(len(docs) * 0.75))
        for position, doc in enumerate(docs):
            split = "selection" if position < split_count else "holdout"
            reference = doc["reference"]
            lang = doc["lang"]
            document = doc["document"]

            # r: сам R
            pairs.append(
                {
                    "doc_id": doc["doc_id"],
                    "lang": lang,
                    "cand_id": "r",
                    "system": "identity",
                    "document": "",
                    "reference": reference,
                    "candidate": reference,
                    "cand_sha256": sha256_text(reference),
                    "doc_sha256": "",
                    "ref_sha256": sha256_text(reference),
                    "split": split,
                    "domain": domain,
                    "source": doc["source"],
                }
            )

            # paraphrase: Qwen парафраз R
            print(f"  {doc['doc_id']}/paraphrase", flush=True)
            para_prompt = PARAPHRASE_PROMPTS[lang]
            paraphrase = qwen_generate(
                qwen_client, para_prompt.format(text=reference)
            )
            pairs.append(
                {
                    "doc_id": doc["doc_id"],
                    "lang": lang,
                    "cand_id": "paraphrase",
                    "system": "qwen3-8b@paraphrase",
                    "document": "",
                    "reference": reference,
                    "candidate": paraphrase,
                    "cand_sha256": sha256_text(paraphrase),
                    "doc_sha256": "",
                    "ref_sha256": sha256_text(reference),
                    "split": split,
                    "domain": domain,
                    "source": doc["source"],
                }
            )

            # partial: 60% предложений R
            partial = build_partial(reference, lang)
            if partial != reference:
                pairs.append(
                    {
                        "doc_id": doc["doc_id"],
                        "lang": lang,
                        "cand_id": "partial",
                        "system": "truncation@60pct",
                        "document": "",
                        "reference": reference,
                        "candidate": partial,
                        "cand_sha256": sha256_text(partial),
                        "doc_sha256": "",
                        "ref_sha256": sha256_text(reference),
                        "split": split,
                        "domain": domain,
                        "source": doc["source"],
                    }
                )

            # perturb: замены + отрицание
            perturbed = build_perturb(reference, lang, document, rng)
            if perturbed != reference:
                pairs.append(
                    {
                        "doc_id": doc["doc_id"],
                        "lang": lang,
                        "cand_id": "perturb",
                        "system": "perturbation@swap-negate",
                        "document": "",
                        "reference": reference,
                        "candidate": perturbed,
                        "cand_sha256": sha256_text(perturbed),
                        "doc_sha256": "",
                        "ref_sha256": sha256_text(reference),
                        "split": split,
                        "domain": domain,
                        "source": doc["source"],
                    }
                )

            # alt: резюме D от Qwen с другим промптом
            print(f"  {doc['doc_id']}/alt", flush=True)
            alt_prompt = (
                (LONG_ALT_PROMPTS if long_scale else SHORT_ALT_PROMPTS)[lang]
            )
            alt = qwen_generate(
                qwen_client, alt_prompt.format(text=document[:12000])
            )
            pairs.append(
                {
                    "doc_id": doc["doc_id"],
                    "lang": lang,
                    "cand_id": "alt",
                    "system": "qwen3-8b@alt-summary",
                    "document": "",
                    "reference": reference,
                    "candidate": alt,
                    "cand_sha256": sha256_text(alt),
                    "doc_sha256": "",
                    "ref_sha256": sha256_text(reference),
                    "split": split,
                    "domain": domain,
                    "source": doc["source"],
                }
            )

            # fabricated: R следующего документа
            other = docs[(position + 1) % len(docs)]
            pairs.append(
                {
                    "doc_id": doc["doc_id"],
                    "lang": lang,
                    "cand_id": "fabricated",
                    "system": "fabrication@next-doc",
                    "document": "",
                    "reference": reference,
                    "candidate": other["reference"],
                    "cand_sha256": sha256_text(other["reference"]),
                    "doc_sha256": "",
                    "ref_sha256": sha256_text(reference),
                    "split": split,
                    "domain": domain,
                    "source": doc["source"],
                }
            )
        return pairs

    print("building short RU summary pairs...", flush=True)
    summary_rows.extend(make_summary_pairs(ru_short, "short_summary", False))
    print("building short EN summary pairs...", flush=True)
    summary_rows.extend(make_summary_pairs(en_short, "short_summary", False))
    print("building long EN summary pairs...", flush=True)
    summary_rows.extend(make_summary_pairs(en_long, "long_long", True))
    print("building long RU summary pairs...", flush=True)
    summary_rows.extend(make_summary_pairs(ru_long, "long_long", True))

    # -- 5. Проверка длин ------------------------------------------------------
    for row in summary_rows:
        cand_tokens = safe_token_count(tokenizer, row["candidate"])
        ref_tokens = safe_token_count(tokenizer, row["reference"])
        row["cand_tokens"] = cand_tokens
        row["ref_tokens"] = ref_tokens
        if (
            row["domain"] == "long_long"
            and (
                cand_tokens < GOV_REPORT_MIN_TOKENS
                or ref_tokens < GOV_REPORT_MIN_TOKENS
            )
        ):
            row["domain"] = "short_summary"  # понижение если короче

    # -- 6. Запись ---------------------------------------------------------------
    all_rows = sentence_rows + summary_rows
    with Path(args.output).open("w", encoding="utf-8") as handle:
        for row in all_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    counts: dict[str, int] = {}
    for row in all_rows:
        counts[f"{row['domain']}/{row['lang']}/{row['split']}"] = (
            counts.get(f"{row['domain']}/{row['lang']}/{row['split']}", 0) + 1
        )
    manifest = {
        "builder": "scripts/h9_build_v3.py",
        "seed": RANDOM_SEED,
        "domains": sorted({row["domain"] for row in all_rows}),
        "counts": counts,
        "total": len(all_rows),
        "sentence_pairs_source": "v2 paraphrase datasets (ru_paraphraser, cola, QQP, PAWS)",
        "short_summary_sources": {
            "ru": "IlyaGusev/gazeta (MIT)",
            "en": "alexfabbri/multi_news (research use)",
        },
        "long_long_sources": {
            "en": "kmfoda/gov_report (research use)",
            "ru": "Qwen3-8B long summaries of Gazeta (MIT docs, synthetic refs)",
        },
        "candidates": ["r", "paraphrase", "partial", "perturb", "alt", "fabricated"],
        "criteria": "H9-D8: structurally comparable pairs only; full scale coverage",
    }
    Path(args.manifest).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(f"wrote {len(all_rows)} pairs to {args.output}")
    print(f"domain counts: {json.dumps(counts, indent=1)}")


if __name__ == "__main__":
    main()
