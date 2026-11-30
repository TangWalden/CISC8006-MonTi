# Model-Guided Edge Rewiring in MonTi and Its Effect on Fraud Detection

CISC8006 course project by Junyi Tang and Yifan Fan, based on [MonTi](https://github.com/bdi-lab/MonTi).

[English report (PDF)](docs/CISC8006_MonTi_Project_Report.pdf) · [Team slides (download and open in a browser)](docs/slides/MonTi_Team_ML.bento.html) · [Grading criteria and evidence](docs/ASSESSMENT.md)

We tested whether the choice of an individual endpoint affects a graph fraud detector. Starting from the same graph produced by the released MonTi checkpoint, we compared teacher-selected changes with random changes at the same positions. The same-class random control also matches the endpoint classes and number of edits. A separate GAGA detector evaluates the same fraud targets in every condition.

### Full test results

Miss rate is the percentage of fraud-target appearances that GAGA labels benign. A higher value means the detector missed more fraud targets. Values are means over three repeats with fixed model weights.

| Method | GossipCop-S | YelpChi |
|---|---:|---:|
| Released MonTi checkpoint | 44.26% | 30.91% |
| Random endpoints, pooled classes | 44.22% | 31.17% |
| Random endpoints, matched classes | 44.16% | 32.96% |
| Teacher-selected endpoints | **49.19%** | **37.70%** |
| **Paired gain over matched-class random** | **+5.03 percentage points** | **+4.74 percentage points** |

The evaluation covers all 909 GossipCop-S and 548 YelpChi test groups. Targets can appear in multiple groups. The comparison matches physical edits, while teacher selection adds search computation. Earlier studies used the same GossipCop test benchmark; this is not a newly unseen cohort. [Full results and evaluation order](results/channel_full/) · [Development ablations](results/channel_retrieval/)

### Reproduction and earlier experiments

We separately retrained MonTi's learned and random candidate selectors on GossipCop-S with three paired seeds (six runs). Their mean miss rates were 43.73% and 40.19%, compared with 43.70% and 39.13% in the paper. The paired 95% interval for our difference spans zero. This experiment varies the upstream selector during training. The table above holds the upstream checkpoint fixed and varies the downstream endpoint choice. [Reproduction results](evidence/reproduction_summary.json)

The report appendix includes the two negative pilots and the earlier full test on our reproduced checkpoints, which missed its selection criterion. [Pilot results](evidence/improvement_pilot_summary.json) · [Earlier full test](results/final_staged/)

### Project materials

- Inspect the current result tables without models, downloads or API keys: `python -m tools.current_results_check`.
- [Environment, data access and reproduction instructions](docs/REPRODUCING.md)
- [LaTeX source](docs/CISC8006_MonTi_Project_Report.tex) and its [framework figure](docs/MonTi_Evaluation_Framework.pdf). Compile the source twice with XeLaTeX from the `docs` directory using `elsarticle` and Latin Modern fonts.
- [AI use](AI_USAGE.md) · [Contributions](CONTRIBUTIONS.md) · [License](LICENSE.txt)

Junyi Tang owns reproduction, evaluation/statistics and the corresponding report sections. Yifan Fan owns the improvement method, controls/ablations and corresponding report sections. Final slides assign pages 1–7 to Yifan and 8–15 to Junyi, with joint Q&A. Both own the submitted conclusions; AI implementation and execution are disclosed separately.
