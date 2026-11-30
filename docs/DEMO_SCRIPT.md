# Demonstrating the submitted results

This demonstration inspects saved evidence. It starts no training, model or API
call and does not claim a completed rehearsal or an official speaking duration.

1. Open the [final slides](slides/MonTi_Team_ML.bento.html). Yifan explains the
   original attack and the two-channel selection mechanism on slides 1–7.
2. Junyi explains the shared starting graph, same-class and pooled random
   controls, and complete results on slides 8–15. Higher MR means that more
   actual fraud targets were classified as benign.
3. From the repository root run `python -m tools.current_results_check`.
   The standard-library checker recounts the submitted compact results and
   denominators; it does not rerun classifiers or validate raw tensors.
4. Open [the full result table and case discussion](../results/channel_full/).
   Inspect one gain and one loss, then return to the full cohort totals.
   The illustrative cases were chosen after scoring and did not define the
   cohort or tune the method.
5. Both explain the limits: repeated target appearances, fixed-weight repeats,
   earlier use of the GossipCop benchmark, extra teacher search cost, and the
   inconclusive separate six-run reproduction.

[Setup and asset access](REPRODUCING.md) distinguish this quick inspection from
the historical ML replay, which requires retained input stages and checkpoints.
