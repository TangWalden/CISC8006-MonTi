# Inspecting and reproducing the current method

The current report studies teacher-selected candidate endpoints around a frozen
released MonTi attack. Start with the [report](CISC8006_MonTi_Project_Report.pdf),
[two-dataset results](../results/channel_full/) and
[method implementation](../experiments/channel_retrieval/cr_core.py).
The earlier standalone target-edge reallocation is a separate experiment.

## Quick check without models or downloads

From the repository root, run with Python 3.8 or newer:

```bash
python -m tools.current_results_check
```

This standard-library command checks the current saved seed counts, MR means,
paired differences/conditional intervals, matched physical costs, complete
registered denominators and both published result tables. It reads only public
JSON and Markdown, writes no files and makes no model, tensor, dataset or network
calls. It does not replay raw predictions, independently reconstruct group
membership, or replace the original saved-tensor audit.

The comparison retains all 909 GossipCop-S and 548 YelpChi TEST groups. Per
repeat, their denominators are 10,515 and 2,682 target appearances; unique-target
counts are 1,221 and 2,452. Targets can occur in several groups. The three
repetitions condition on fixed author and teacher weights, rather than three
independent upstream/teacher trainings. MR includes every registered target
appearance, including targets already missed before attack.

The older `python -m tools.check_results` and
`python -m tools.apply_reallocation --input examples/reallocation_input.json --output work/reallocated.json`
check the historical reallocation study only. They do not reproduce the current
two-channel table. Full test discovery also includes optional PyTorch tests;
it is not a guaranteed standard-library-only quick check.

## Source and environments

| Purpose | Source or environment |
|---|---|
| Current endpoint ranking and STOP rule | [channel retrieval](../experiments/channel_retrieval/), especially `cr_core.py`, and the reused [gradient core](../experiments/gradient_retrieval/gr_core.py) |
| Full-cohort orchestration, sealing and saved audit | [channel full](../experiments/channel_full/); execution source `7eeee3d0e043f7e2a62a313b165c94d2ae23cd55` |
| Development-selected method | Source `6e2982ccf3634a1b924d561f92ff14b7163be075`; two substitutions, three donor slots, eight shortlisted endpoints per TRAIN class/slot |
| Optional local CPU review environment | [`pyproject.toml`](../pyproject.toml) and [`uv.lock`](../uv.lock): Python 3.11, Torch 2.3.0 and DGL 2.2.0. This is explicitly **not** the scientific reproduction environment; a lock file alone does not establish local compatibility. |
| Recorded scientific environment | Linux, Python 3.8.20, Torch 1.13.1+cu117, DGL 1.1.2+cu117, NumPy 1.24.4, SciPy 1.10.1; [runtime](../environment/runtime.json) and [package lock](../environment/pip-freeze.txt) |

The current algorithm and experiment sources are present. Its execution also
uses historical helpers, including `course.dual_surrogate` and
`course.feature_polish`, from the frozen
[`ca093d8` runtime](https://github.com/TangWalden/CISC8006-MonTi/tree/ca093d8b12ea153a076b02bbdbc4ede58508560c).
Those helpers are not in the current `course/` directory. Preserve Git history
when reviewing the archived source. For example, this restores a separate code
worktree only; it does not obtain assets or recreate registered input stages:

```bash
git worktree add --detach ../monti-scientific-runtime ca093d8b12ea153a076b02bbdbc4ede58508560c
```

## Assets and full ML replay

This checkout is **not a self-contained fresh-clone ML rerun bundle**. The
[compact protocol](../results/channel_full/protocol_summary.json) and
[execution record](../results/channel_full/execution.json) identify the exact
original protocol, sources, input hashes, cohorts and private stage paths.
The compact protocol omits complete membership and native-card references; it
cannot substitute for the original registered protocol.

| Required input | Where it comes from and current availability |
|---|---|
| Official processed graphs/splits, author generator/config and detector weights | [Official MonTi repository](https://github.com/bdi-lab/MonTi) and its [linked release folder](https://drive.google.com/drive/folders/1E2FE8zDIS4XZA6Fxe5l3hTrXUnfhJ2gr). Follow the [retained upstream setup notes](https://github.com/TangWalden/CISC8006-MonTi/blob/ca093d8b12ea153a076b02bbdbc4ede58508560c/docs/UPSTREAM_README.md). Large binaries are not included here; separate asset licences still apply. |
| Prepared YelpChi assets and caches | [Preparation metadata and hashes](../results/yelpchi_readiness/). The [preparation script](../experiments/yelpchi_assets/remote_asset_prepare.py) requires its original `asset_manifest.json`, which is not included in this checkout; the script alone is not a complete downloader bundle. |
| Independently TRAIN-fitted teacher checkpoints | Retained private run artifacts. GossipCop fitting source is in [the historical teacher module](https://github.com/TangWalden/CISC8006-MonTi/blob/ca093d8b12ea153a076b02bbdbc4ede58508560c/course/feature_polish/teacher.py); YelpChi fitting source is [here](../experiments/yelpchi_validation/teacher.py). No public download of these fitted checkpoints is supplied. |
| Native GossipCop captures, original registrations, parent-stage sources and cache/input files | The hash-bound private stages referenced by the full protocol. Source/configuration history is retained, but compact exports do not contain these large or intermediate files. |

A full replay therefore needs the original complete protocol and every bound
input, or a separately documented rebuild and registration. The code verifies
hashes, runtime commit and historical paths rather than silently replacing
missing inputs. `prepare.py` itself depends on completed parent stages; it does
not reconstruct them from the public summaries.

The recorded Linux entry point was the following, from the archived runtime
with its locked environment and complete registered stage:

```bash
cd /home/tjy/Project/MonTi-course
bash course/run.sh runs/channel_full_20261116_attempt1/source/driver.py \
  --stage /home/tjy/Project/MonTi-course/runs/channel_full_20261116_attempt1
```

This is an execution reference, not the quick check: the retained stage has
already completed and uses exclusive output creation. It must not be overwritten
or invoked as a new run. The driver also contains Linux/QY-specific paths and
requires four selection workers, at least 48 GiB available memory and 40 GiB
free disk. A new machine needs an explicitly prepared asset/input layout and
new output stage; copying the compact JSON or installing the review environment
does not provide those inputs. No full replay is started by this guide.

## Original component reproduction

The separate six-run learned-versus-random reproduction gave 43.7280% versus
40.1902% GAGA MR, compared with paper Table 5's 43.70% versus 39.13%. Its paired
difference is +3.5378 pp with nominal 95% interval [-1.5415, 8.6171] pp:
**inconclusive**. See the [saved summary](../evidence/reproduction_summary.json)
and [frozen protocol](https://github.com/TangWalden/CISC8006-MonTi/blob/ca093d8b12ea153a076b02bbdbc4ede58508560c/course/PROTOCOL.md).
It retains the implementation's incidence-based budget, which differs from the
paper's unique-neighbor definition; historical checkpoint/training equivalence
and the Table 4/Table 5 discrepancy remain limitations. The current fixed-author
endpoint study does not replace that reproduction conclusion.
