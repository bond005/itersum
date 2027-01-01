# H10. Selecting a BERTScore encoder and layer for long answers

[Русский](H10-natural-answers_ru.md) · [Plan](PLAN.md) · [Corpus and annotation](H10-corpus.md) · [Execution and acceptance](H10-execution.md)

**H10-D1 · revision 2 · preregistration draft.** Requirements specified. The offline D6a example is implemented and verified ([contract](H10-d6a-offline.md), [report](../reports/H10-d6a-offline.md)); the pilot pipeline is running ([reports](../reports/H10-pilot-run.md), [smoke](../reports/H10-smoke.md)). The study lead approved the decision thresholds δ=0.02 and ε=0.02 on 2027-01-01; the pilot budget ceiling is 1,000 RUB (lead, 2027-01-01). Changing the thresholds after seeing final results requires fresh evaluation data. Human annotation scope (lead, 2027-01-02): a small calibration panel only (~120 responses); mass human annotation is rejected — labels at scale come from the pinned frontier LLM judges calibrated against the panel (D4c, D6a.5).

## Objective and scope of inference

We want BERTScore to be useful for evaluating modern language model answers against a reference. Two answers identical for their first 600 tokens are indistinguishable after truncation to 512. Processing all windows retains the ending. Full context may help further because representations near the end can depend on the beginning. We test these effects separately.

The user specifies language, task, feasible length and candidate encoders. Return the chosen configuration, performance on new tasks, uncertainty and computational cost. Reference agreement alone cannot establish factual truth, source sufficiency or dialogue quality. H10 is an offline study. It leaves `itersum` acceptance thresholds and defaults unchanged.

### Replication and extensions

- [Zhang et al., ICLR 2020, §§3–4, Appendix B](https://openreview.net/forum?id=SkeHuCVFDr) tuned layers against human segment ratings on WMT16 and evaluated elsewhere. Retain this separation. Selecting a metric encoder and using that metric to select an answer are distinct operations.
- [Bruches, Baturova and Bondarenko, 2025, §§5–7](https://doi.org/10.15514/ISPRAS-2025-37%283%29-10) compared layers across Russian tasks, used cross-model judgments and three prompts. We test agreement with people and transfer to a new generator family. We include mBERT and XLM-R from that study. Inference is limited to the D5a panel and cannot establish superiority over ByT5.
- In [H9-D5.1](../reports/H9-gte-bertscore.md), rewrite, shortening and ending substitution explained much of the agreement with judges. In [release 3.0](https://huggingface.co/datasets/bond005/bertscore-text-pairs/tree/v3.0), after centering by edit type the selected long-answer configurations obtained 0.175 (EN) and 0.282 (RU). Long pairs stayed below 1,600 tokens. H10 therefore requires independent answers, within-task comparisons and cases beyond 4,096 tokens. Treat all H9 materials as previously inspected.

The study tests transfer of layer selection and the effect of context with token matching held fixed. A further question is whether open encyclopedia articles can support selection where rated outputs are scarce. Claims of novelty require the updated review in D6d.

## Work map and responsibilities

This document defines hypotheses and decisions. [D2–D4](H10-corpus.md) define observations, provenance, eligibility, splits and targets. [D5–D6](H10-execution.md) define computation, statistics, commands, output formats and release. [Shared templates](H10-prompts.json) supply exact prompts. If translations diverge, stop the freeze and correct both. Record operational results in paired reports `reports/H10-<run>.md` and `reports/H10-<run>_ru.md`.

| ID | Dependency and owner | Verifiable outcome |
|---|---|---|
| D1 | Study lead | Approve hypothesis version, effect, language, primary task, exclusions and cost before selection |
| D4a → D6a | Data engineer and independent reviewer | Schemas and offline examples pass; check ten QIDs before expanding the pilot |
| D2, D3a, D3b | Source curator after D4a | Three distinct datasets with rights, provenance and overlap checks |
| D4b, D4c | Annotation coordinator | Blinded ratings and agreement audit. Test custodian isolates final data |
| D5a–D5c | Analyst | Matched score matrix, frozen choices and transfer evaluation |
| D6a → D6b | Lead and test custodian | Pilot report, funding decision, frozen main protocol and one final test |
| D6c, D6d | Independent reproducer | Public data, selector and verified publication tables |

Start by implementing and checking the offline D6a example against this revision. Pilot D2–D5 on development material only. After D6a, repeat on fresh data under D6b. Give the test custodian separate access. Withhold test texts, labels and distributions from the analyst until selections are frozen.

## Observations and hypotheses

**A (D2)** compares independent answers to one task. **B (D3a)** compares an original with a translation of another edition on the same entity. **C (D3b)** compares preferences between articles about different entities. A determines the recommendation for generation. B and C test distinct forms of transfer. Never pool A, B and C in a correlation.

Primary population A: extended source-grounded answers (`grounded_qa`), separately EN and RU, both reference and candidate above 512 and at most 8,192 tokens under both modern encoders. Require editorial or expert references and three complete core generator responses. Ratings come from the calibrated frontier LLM judges; the D4c calibration panel supplies the human ratings (two readers per item) used for the gates and the judge calibration. D4c specifies blind sampling. Require length eligibility for all three responses for matched comparison. Report task attrition and repeat descriptive analysis on all available pairs including short refusals. Keep other tasks, asymmetric pairs, model references and the fourth generator separate.

Notation: `r` is signed pair-level Pearson correlation with the primary target rating — the mean human rating on the D4c calibration panel, the calibrated frontier-LLM judge rating elsewhere. Both targets are reported; claims about people are made through the calibrated judges with the measured calibration error (D6a.5). `M` is the selected modern configuration, `L` the selected legacy configuration, both frozen on development against model ratings. `W(M)` uses the same layer and weights in 512-token windows. `T(M)` retains only the prefix. Positive differences always mean greater agreement with people.

| ID | Contrast on matched pairs | Decision |
|---|---|---|
| H10-H1 | `r(M) − r(L)` | Does the modern configuration deliver a practically relevant gain? |
| H10-H2 | `r(M) − r(W(M))` | What does joint encoding add when all tokens are retained? |
| H10-H3 | `r(W(M)) − r(T(M))` | What does retaining the ending add? Secondary analysis |
| H10-H4 | `r(B→A) − r(A→A)` | Does selection on articles retain quality on answers? Also test A→B and A→C per D5c |
| H10-H5 | `r(M) − r(L)` on short answers to the same tasks | Check for material degradation without retuning |

H1 and H2 in two languages form one family of four planned comparisons. Minimum useful gain `δ=0.02` in r units and acceptable loss for H4 and H5 `ε=0.02` are working assumptions about switching costs, not H9 estimates; approved by the study lead on 2027-01-01. D6a must still show sensitivity at 0.01 and 0.03 before main collection. D5b defines intervals.

For H1/H2 a lower bound above δ supports a useful gain. An upper bound below δ rules out a gain of that size under the analysis assumptions. Other outcomes are inconclusive. Equality at the boundary does not confirm a gain. For example, [0.005, 0.040] at δ=0.02 is insufficient for a recommendation; [0.021, 0.040] passes this criterion. For H4/H5 require a lower bound above −ε and treat findings as exploratory. Distinguish absence of effect from lack of evidence. Without human validation, power or eligible holdout data, report exploratory results only.

Replacing a legacy encoder for a particular long-answer task requires H1, D4c validation and compliance with resource limits. Attribution to context also requires H2. A joint short- and long-answer recommendation additionally requires H5. When inconclusive, retain the incumbent and show alternatives and costs. For instance, positive H1 with inconclusive H2 permits a long-answer recommendation without a causal claim. Do not extrapolate across languages.

## Threats and stopping conditions

Check within-task score variation, generator–judge style similarity, editorial dependence, translation errors and shifts in dates of reported events. Public overlap checks cannot rule out prior model exposure to Wikipedia. Use D3a, D4c and D5c. Log any post-freeze change with reason, time, affected rows and results available then. If it affects the contrast, reclassify that test as development and require fresh confirmation.
