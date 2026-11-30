# AI use

Codex supported paper/code analysis, protocol design, implementation, execution
supervision, saved-record audits and writing. These activities are disclosed as
AI assistance rather than attributed to either student as manual implementation.
The owner confirmed the [final division of responsibility](CONTRIBUTIONS.md)
on 30 November 2026.

## Three project phases

| Phase | AI work and consequential decision | Evidence and human involvement |
|---|---|---|
| Understanding and planning | Inspect the original claim, candidate flag, target denominator and incidence-based implementation budget. Preserve differences from the paper. | [Reproduction](evidence/reproduction_summary.json), [scope](docs/REPRODUCING.md#original-component-reproduction). The owner questioned group selection and fairness, requiring explicit controls and complete denominators. |
| Implementation, testing and execution | Implement registered comparisons, run checks and experiments, retain failures, and audit saved counts/tensors. Preserve the inconclusive six-run reproduction. | [Full-run source](experiments/channel_full/), [execution record](results/channel_full/execution.json), [earlier full test](results/final_staged/). The owner explicitly instructed implementation and execution; this authorization is not a manual code-review record. |
| Improvement and critical analysis | Analyze failures; test and reject unsuccessful variants; compare TRAIN-class endpoint search against same-class and pooled random controls. Separate positive results from extra search cost and fixed-checkpoint uncertainty. | [Development and ablations](results/channel_retrieval/), [full results and negative cases](results/channel_full/), [earlier studies](results/previous_studies.csv). The owner rejected unsupported improvement claims and requested case-driven changes and fair random comparisons. |

## Critical direction change and limits of verification

The owner challenged the value of saving attack cost and the fairness of an
improvement that failed to beat random edits. The team workflow retained those
negative outcomes and moved to a comparison that holds edit positions/classes
and physical budgets fixed. The current table reports the measured comparison
against both random controls, with all groups retained. This is a recorded
owner-level critical decision, not a claim of a signed student source-code
walkthrough or instructor approval.

Agent-authored audits establish only their stated saved-record checks. They do
not substitute for human technical review, personal contribution verification,
rehearsal or individual defense. No such completion is asserted here.

## External models and final editing

Earlier experiments made 120 DeepSeek fusion calls and 15 scheduling calls;
neither established an overall LLM advantage. The final two-channel endpoint
method uses no LLM and introduces no new training. Counts, API use, unsuccessful
attempts and subsequent design changes remain in the
[detailed dated log](https://github.com/TangWalden/CISC8006-MonTi/blob/67afb3ca0da7d7318461d082088e3e3bf81d396f/AI_USAGE.md).
Credentials are excluded from published files.

The final editing pass shortened the submission navigation, recorded the
owner-confirmed responsibility division, added a standard-library checker for
the current tables and selected the supplied final slides. Online collaboration
credentials were removed from the offline slide copy while preserving its
content and notes. This pass adds no scientific model or API calls and changes
no experimental results.
