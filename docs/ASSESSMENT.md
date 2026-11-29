# CISC8006 grading criteria and project evidence

Start with the [English report](CISC8006_MonTi_Project_Report.pdf). The main text covers the component reproduction, the released-checkpoint evaluation on both datasets and the candidate-ranking ablation. The appendix covers the three hypotheses, two pilots, a retrospective pilot cost comparison and the earlier full evaluation on our reproduced checkpoints.

| Course component | Points | Where to verify it |
|---|---:|---|
| Scope and understanding | 5 | Report introduction and [claim, paper and implementation comparison](REPRODUCING.md#claim-and-paper-comparison) |
| Reproduction protocol and evaluation design | 10 | [Frozen protocol](https://github.com/TangWalden/CISC8006-MonTi/blob/ca093d8b12ea153a076b02bbdbc4ede58508560c/course/frozen_protocol.json) and [paired seed results](../evidence/reproduction_summary.json) |
| Pilot implementation and audit readiness | 10 | Report appendix, [pilot outcomes](../evidence/improvement_pilot_summary.json) and [development results](../results/channel_retrieval/) |
| Final reproduction and difference analysis | 20 | Report reproduction section and [six-run result](../evidence/reproduction_summary.json), including differences from the paper and the paired interval |
| Improvement experiments and ablations | 20 | [Full test on reproduced checkpoints](../results/final_staged/), [released-checkpoint full test on both datasets](../results/channel_full/) and [candidate-ranking ablation on development groups](../results/channel_retrieval/) |
| Repository, report and agent record | 15 | [Final English report](CISC8006_MonTi_Project_Report.pdf), [setup and data access](REPRODUCING.md), [AI use](../AI_USAGE.md) |
| Presentation and demonstration | 5 | [Team presentation](slides/MonTi_Team_ML.bento.html) and [demo materials](ARCHIVE.md) |
| Individual technical defense | 10 | Report method figure and paired outcome analysis support each member's oral explanation |
| Individual contribution | 5 | [Team contribution record](../CONTRIBUTIONS.md) and each member's own account |

The two pilot results and the earlier full-test result are retained in the report. The pilot time-limit comparison and the distinct-target weighting check are retrospective analyses of saved outputs. The main released-checkpoint comparison matched graph edits across arms. Its controls did not match total search computation.

Instructor confirmation of the reproduction tier, pilot approvals and eligibility of post-freeze material is pending in the public record. The official submission is the team ZIP on UMMoodle. The presentation, individual defense and contribution marks require course or team records.
