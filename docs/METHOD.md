# Current method: teacher-guided endpoint rewiring

This supplements the [final report](CISC8006_MonTi_Project_Report.pdf).
Starting from a graph produced by the released MonTi checkpoint, we hold the
generated features and direct target connections fixed and change selected
non-target endpoints. The question is whether a particular endpoint matters
beyond its label class and the number of changed connections. An independent,
fixed TRAIN-fitted GAGA teacher selects edits; a separate official GAGA detector
evaluates them. The final method uses no LLM and trains no new parameters.

## How endpoints are selected

GAGA groups neighborhood evidence using known labels. The search considers
the two-hop TRAIN-benign and TRAIN-fraud summary channels. These are existing
label-grouped input channels, not newly invented physical relation types.
Both endpoint pools use **known TRAIN labels only**. Validation/test endpoint
labels and official-detector predictions never select an edit.

1. Choose at most three existing candidate slots using their coverage of the
   targets. Eligible replacements exclude targets, existing candidates and
   original one-/two-hop target neighbors.
2. For each available slot and each TRAIN class, use the teacher's input
   derivative to rank real endpoints from that class's legal pool. Shortlist
   up to eight endpoints per class and slot.
3. Score the shortlisted graph versions with the teacher. Accept the best
   replacement only when it decreases the group's mean
   `sigmoid(fraud_logit - benign_logit)` by more than `1e-5`; otherwise stop.
   Accept at most two replacements in distinct slots.
4. Rebuild every final graph physically and check its canonical GAGA input.
   Seal the choices for **both datasets before either official TEST scoring**.

The replacement retains a slot's injected-node attachments while changing its
original-node endpoint. Target membership/order, injected features, direct
target attachments, injected-to-injected edges, each injected node's degree,
and actual node/edge budgets stay fixed. Selected candidate identities change
intentionally. See the [search implementation](../experiments/channel_retrieval/cr_core.py),
[geometry and donor rule](../experiments/gradient_retrieval/gr_core.py), and
[frozen settings and input hashes](../results/channel_full/protocol_summary.json).

## Controls and measured scope

| Condition | Endpoint choice |
|---|---|
| Released checkpoint | Original attack, not a clean graph |
| Teacher-selected | Search above |
| Same-class random | Same changed slots, endpoint classes and exact edge dose |
| Pooled-class random | Same changed slots and edge dose, without class matching |

All original groups and target occurrences remain in the denominator, including
already-missed targets and unchanged cases. Higher miss rate means a stronger
attack. The [full comparison](../results/channel_full/) covers all 909
GossipCop-S and 548 YelpChi TEST groups. Mean gains over same-class random are
5.03 and 4.74 percentage points, respectively. The
[development ablation](../results/channel_retrieval/) compares gradient-ranked
and uniform shortlists with the same per-step verification width.

The comparisons match physical edits and official-detector calls. They **do
not match total search computation**: teacher selection adds forward/backward
calls, and stopping can change the work. The full run took 4.31 CPU hours.
Uniform-shortlist verification width is a control for that part of the search,
not proof of equal total runtime or cheaper attacks.

Three repetitions share fixed upstream and teacher weights; they are not
three independent model trainings. Targets recur across groups, so occurrence
counts are correlated. Earlier studies used the same GossipCop-S TEST groups:
this is a frozen-benchmark evaluation, not confirmation on a previously unseen
cohort. Illustrative cases were chosen after scoring and did not change the
method or cohort. The [evaluation timeline](../results/channel_full/#evaluation-order-and-case-selection)
and [execution trace](../results/channel_full/execution.json) retain these boundaries.

The separate learned/random training reproduction remains inconclusive.
Its baseline and the released-checkpoint experiment are different comparisons;
their percentages must not be subtracted as a paired gain. The earlier trained
staged method's [full test was negative](../results/final_staged/).
Its [original method description](https://github.com/TangWalden/CISC8006-MonTi/blob/39f07b222fc520d4749bc87f038562b528226edd/docs/METHOD.md)
is preserved at an immutable commit. The current source is included, but exact
ML replay still needs the recorded data/models and frozen inputs described in
[reproduction and artifact access](REPRODUCING.md); a hash of a private input
does not itself supply that input.
