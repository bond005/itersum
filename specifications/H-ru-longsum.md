# H1–H8. RuLongSum: publishing Russian long-document benchmarks

[Русский](H-ru-longsum_ru.md) · [Plan](PLAN.md) · [Original E7 protocol](E7-ru-corpus.md) · [Stage E report](../reports/E-stage.md)

**Planned.** E7 measurements are complete. Public editions, new tasks and their validation are pending. The goal is to compare summarization systems without installing `itersum`. Names are provisional until H1. Start with legal documents while reviewing fiction. Allow 11–19 working days for H1–H7, excluding further annotation, compute queues and external review.

## H1. Freeze sources and establish rights

1. Select the 20 `legal` entries out of 38 documents from `data/ru-corpus/manifest.json` and all 30 works from `data/ru-corpus/fiction/manifest.json`. Exclude reserves, calibration texts and Gazeta. Freeze `E7-original`: Git revision, ordered IDs and SHA-256 of sources, all references and actual evaluation inputs. Reconcile IDs with E7 runs. Record discrepancies before transformation and preserve E inputs and reports.
2. Check source, edition, date and rights per ID. Verify applicability of Russian Civil Code art. 1259(6) to official documents. Establish human and model involvement, independence, instructions, verification and permission to distribute each `a1`, `a2` and `judge` text. IDs alone do not establish human annotation. Verify Wikisource edition rights. Preserve Wikipedia permalinks, attribution history, CC BY-SA terms, license version and a description of changes. Unresolved rights block even private upload of the affected corpus.
3. Check similar benchmarks, naming conflicts, current `main`, [task contribution rules](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/new_task_guide.md) and maintainer interest in both tasks. References: [accept](https://huggingface.co/datasets/bond005/accept) and [NEREL-bench](https://github.com/EleutherAI/lm-evaluation-harness/tree/main/lm_eval/tasks/nerel-bench).

Acceptance: provenance, rights and release eligibility recorded for each of 50 IDs. List missing evidence as blockers by ID.

## H2. Review and clean pairs

Trace `scripts/build_ru_docs.py` and `scripts/run_ru_eval.py` through to actual metric inputs. Remove template headings and adjudicator IDs from legal abstracts. All 30 source plot references contain “править код”. Strip interface elements and tables of contents while preserving meaningful headings, order and endings. Check full texts too. Manually review every pair, plot section boundaries, volume completeness, edition alignment and legal conditions. Record decisions and changes by ID. Inspect suspicious lengths manually without automatic truncation.

Acceptance: cleaning is idempotent. No empty records, duplicate IDs or texts, interface strings or omissions. Report length and compression distributions by corpus. When only references change, rescore saved predictions after checking IDs and inputs. Regenerate for changed inputs, instructions or decoding. Keep version 1.0 results separate from E7.

## H3. Prepare two private Hugging Face repositories

`scripts/build_ru_longsum.py` reads verified manifests and writes Parquet and checksums. `scripts/validate_ru_longsum.py` checks local or downloaded editions. `scripts/publish_ru_longsum.py` defaults to a dry run and requires an explicit destination and successful H1–H2 checks to write. Test private repositories first. Each corpus has one `test` split using standard `datasets` without loading scripts.

| Repository | Rows | Additional fields |
|---|---:|---|
| `bond005/ru-longsum-legal` | 20 | `document_type`, `document_date` (nullable), `alternative_summaries` (a1 then a2) |
| `bond005/ru-longsum-fiction` | 30 | `author`, `publication_year` (integer), `genre`, `source_revision`, `reference_url`, `reference_revision` |

Shared strings: `id`, `title`, `text`, `summary`, `source_url`, `retrieved`, `text_sha256`. `summary` contains the adjudicated abstract or cleaned plot. Integer `token_count` (`cl100k_base`) and `word_count` (whitespace split) describe `text`. Hash published UTF-8 text. EN/RU cards cover intended use, schema, sources, annotation, component licenses, statistics, examples, protocol, results, limitations and citation. Explain small samples, changing laws and possible book memorization.

Acceptance: in a clean environment `load_dataset(repo, split="test", revision=sha)` reproduces schema, order, all values and hashes. Test rejection of corrupted rows, missing summaries, edition changes and split contamination.

## H4. Implement standalone harness tasks

Start on local files alongside H3. Branch `add-ru-longsum` in the [fork](https://github.com/bond005/lm-evaluation-harness) from current EleutherAI main. Add `lm_eval/tasks/ru_longsum/`, group `ru_longsum`, shared template, two YAMLs, `utils.py`, README and tests. Pin dataset SHAs after H6. Both use `generate_until`, zero shots, deterministic decoding, full `text` and target `summary`.

- `ru_longsum_legal`: subject, provisions, conditions, exceptions, numbers and deadlines, no speculation, at most 350 words.
- `ru_longsum_fiction`: chronology, characters, causes, consequences and ending, no literary analysis.

Use pilots to freeze exact instructions, response limits and stop conditions per task before main runs. Document context requirements. Check the full prompt plus answer allowance before sending. If the adapter cannot verify absence of truncation, exclude the result from full-context evaluation with a reason. Publish missing counts and IDs.

Use [E2](E2-metrics.md) ROUGE-1/2/L F1 and verify Cyrillic tokenization after normalization. Report tasks separately without a combined mean. BERTScore and paired comparisons stay in `itersum`. Test per-pair parity with E2, case, `ё`, numbers, punctuation, empty answers (zeros), identical texts containing bigrams (ones), exact context fit and one-token overflow. No silent metric substitution. Both tasks must run in a clean harness environment.

## H5. Establish baselines

After H3–H4 compare the first N sentences (fix N in advance), single-pass prefix, full context where supported and `itersum` with N=1. Separately test candidate selection when F2 is ready. For fiction add title and author alone without book text. For legal documents measure agreement among a1, a2 and the adjudicated abstract. Do not maximize the primary score over alternatives.

Separate full context from fixed budgets. Within comparisons hold model, instruction, answer limit and shared IDs fixed. Record truncation policy, tokenizer, revisions, counters, time and errors. Save per-ID scores and paired intervals per [E9](E9-thresholds.md). Report cleaning effects separately. A high plot score alone cannot establish context use.

## H6. Release data

After H1–H5 verification and owner authorization, make both repositories public, tag `v1.0`, record SHAs, create a RuLongSum collection and cross-link resources. Repeat H3 anonymously with an empty cache. Acceptance: both revisions are accessible by SHA and match validated data exactly.

## H7. Submit tasks to EleutherAI

After H6 and owner authorization submit one PR covering both tasks. Include the contribution checklist, commands, data links, versions, results, limitations and tests. Verify group and task registration, pilot execution and CI. Record the URL and review status separately from merger.

## H8. Maintenance and scope

Use published revisions in new experiments. Audit actual [E10](E10-longqa.md) YAML resolution, limits and metrics. `ru_2wikimultihopqa` and `librusec_mhqa` already exist. Add no LIBRA duplicates. Give local variants distinct names if needed and preserve mappings to past runs. Consider InfiniteBench and RadGraph fixes separately only after reproducing against current upstream. Do not redistribute third-party corpora or medical data. Adding the 18 reserves requires annotation and a new version. Assess readiness for a separate paper.

Maintain bilingual `reports/H-ru-longsum` with H1–H8 status, blockers, commands and acceptance evidence. Apply project TDD and checks to code. Flush phase and progress logs during long runs.
