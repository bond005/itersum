#!/usr/bin/env python3
"""H9 (итерация 2): расширить выборку и holdout сбалансированными кандидатами.

Проблема итерации 1: F1 всех пар лежал в [0.81, 1.0] (измерено). Новые
строители закрывают середину и низ шкалы:

- ``unrelated`` — 3 случайных предложения ДРУГОГО документа того же языка
  (детерминированно, seed 42): низкий F1;
- ``shuffle`` — до 12 предложений документа в перемешанном порядке:
  средний F1;
- ``mix`` — 2 предложения своего + 2 чужого документа: средний F1;
- ``paraphrase`` — парафраз эталона моделью Qwen3-8B (vLLM на «Каскаде»,
  порт 18213 — НЕ судья): лексически иной, семантически тот же;
- ``antonym`` — пересказ эталона с противоположным смыслом (Qwen3-8B).

Существующие строки файлов пар не меняются (тексты заморожены — кэш
разметки сохраняется); добавляются только отсутствующие кандидаты.
Генерация идемпотентна: при повторном запуске тексты не регенерируются.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from itersum.evaluation.h9_pairs import RANDOM_SEED, sentences

QWEN_ENDPOINT = "http://127.0.0.1:18213/v1"
QWEN_MODEL = "qwen3-8b"
MAX_ATTEMPTS = 3

_PROMPTS = {
    "paraphrase": {
        "ru": (
            "Перефразируй следующий текст так, чтобы сохранились все факты, "
            "числа, имена и общий смысл, но формулировки и порядок слов "
            "изменились. Верни только перефразированный текст, без пояснений.\n\n"
            "Текст:\n{text}"
        ),
        "en": (
            "Paraphrase the following text so that all facts, numbers, names "
            "and the overall meaning are preserved, but the wording and word "
            "order change. Return only the paraphrased text, no explanations.\n\n"
            "Text:\n{text}"
        ),
    },
    "antonym": {
        "ru": (
            "Перепиши следующий текст так, чтобы смысл каждого утверждения "
            "стал противоположным, но сохранились те же сущности, числа, имена "
            "и структура. Верни только переписанный текст, без пояснений.\n\n"
            "Текст:\n{text}"
        ),
        "en": (
            "Rewrite the following text so that the meaning of every statement "
            "becomes the opposite, while keeping the same entities, numbers, "
            "names and structure. Return only the rewritten text, no "
            "explanations.\n\n"
            "Text:\n{text}"
        ),
    },
}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def other_document(docs: list[dict[str, str]], position: int) -> dict[str, str]:
    return docs[(position + 1) % len(docs)]


def build_unrelated(
    document: str, other: dict[str, str], lang: str, rng: random.Random
) -> str:
    parts = sentences(other["document"], lang)
    if len(parts) <= 3:
        return " ".join(parts)
    chosen = sorted(rng.sample(range(len(parts)), 3))
    return " ".join(parts[index] for index in chosen)


def build_shuffle(document: str, lang: str, rng: random.Random) -> str:
    parts = sentences(document, lang)[:12]
    rng.shuffle(parts)
    return " ".join(parts)


def build_mix(
    document: str, other: dict[str, str], lang: str, rng: random.Random
) -> str:
    own = sentences(document, lang)[:2]
    foreign = sentences(other["document"], lang)
    chosen = sorted(rng.sample(range(len(foreign)), min(2, len(foreign))))
    return " ".join(own + [foreign[index] for index in chosen])


def _generate(client: Any, prompt: str) -> str:
    import openai

    last_error: Exception | None = None
    for attempt in range(MAX_ATTEMPTS):
        try:
            response = client.chat.completions.create(
                model=QWEN_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.4,
                seed=RANDOM_SEED,
                max_tokens=512,
            )
            content = response.choices[0].message.content
            if isinstance(content, str) and content.strip():
                return content.strip()
            last_error = RuntimeError("empty response")
        except openai.OpenAIError as error:
            last_error = error
        import time

        time.sleep(2.0**attempt)
    raise RuntimeError(f"qwen generation failed after {MAX_ATTEMPTS} attempts: {last_error}")


def llm_candidate(client: Any, builder: str, reference: str, lang: str) -> str:
    template = _PROMPTS[builder][lang]
    return _generate(client, template.format(text=reference))


def extend_pairs(pairs_file: Path, manifest_file: Path | None, workdir: Path) -> None:
    rows = [
        json.loads(line)
        for line in pairs_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    docs: list[dict[str, str]] = []
    seen: set[str] = set()
    for row in rows:
        if row["doc_id"] not in seen:
            seen.add(row["doc_id"])
            docs.append(
                {
                    "doc_id": row["doc_id"],
                    "document": row["document"],
                    "reference": row["reference"],
                    "lang": row["lang"],
                }
            )
    existing = {(row["doc_id"], row["cand_id"]) for row in rows}

    import openai

    client = openai.OpenAI(api_key="EMPTY", base_url=QWEN_ENDPOINT)
    rng = random.Random(RANDOM_SEED)
    added = 0
    generated = 0
    with pairs_file.open("a", encoding="utf-8") as handle:
        for position, doc in enumerate(docs):
            other = other_document(docs, position)
            builders: dict[str, str] = {
                "unrelated": build_unrelated(doc["document"], other, doc["lang"], rng),
                "shuffle": build_shuffle(doc["document"], doc["lang"], rng),
                "mix": build_mix(doc["document"], other, doc["lang"], rng),
            }
            for builder in ("paraphrase", "antonym"):
                if (doc["doc_id"], builder) in existing:
                    continue
                builders[builder] = llm_candidate(
                    client, builder, doc["reference"], doc["lang"]
                )
                generated += 1
                print(f"generated {doc['doc_id']}/{builder}", flush=True)
            for builder, candidate in builders.items():
                if (doc["doc_id"], builder) in existing:
                    continue
                row = {
                    "doc_id": doc["doc_id"],
                    "lang": doc["lang"],
                    "cand_id": builder,
                    "system": f"{builder}@h9-v2",
                    "document": doc["document"],
                    "reference": doc["reference"],
                    "candidate": candidate,
                    "cand_sha256": sha256_text(candidate),
                    "doc_sha256": sha256_text(doc["document"]),
                    "ref_sha256": sha256_text(doc["reference"]),
                }
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
                added += 1
    print(f"added {added} pairs ({generated} generated by Qwen3-8B) to {pairs_file}")
    if manifest_file is not None and manifest_file.exists():
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        manifest["h9_v2_extension"] = {
            "builders": ["unrelated", "shuffle", "mix", "paraphrase", "antonym"],
            "generator": {
                "model": QWEN_MODEL,
                "endpoint": QWEN_ENDPOINT,
                "temperature": 0.4,
                "seed": RANDOM_SEED,
                "max_tokens": 512,
                "note": (
                    "Qwen3-8B served on Cascade (job 140648) — not a judge; "
                    "generated texts are frozen with hashes"
                ),
            },
            "purpose": "F1 coverage: iteration 1 had all F1 in [0.81, 1.0]",
            "workdir": str(workdir),
        }
        manifest_file.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--workdir", required=True)
    args = parser.parse_args()
    pairs_file = Path(args.pairs)
    manifest_file = Path(args.manifest) if args.manifest else None
    extend_pairs(pairs_file, manifest_file, Path(args.workdir))


if __name__ == "__main__":
    main()
