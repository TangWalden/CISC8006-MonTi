# Publication support

This directory retains only publication verification and historical figure tools.

- `verify_publication.py`: English-history and committed-checksum guard.
- `plot_evidence.py` and `plot_results_first.py`: sources for the historical
  figures under `docs/figures/`; they do not describe the latest method.
- `run.sh`: launcher for the recorded ML environment. Override `MONTI_PYTHON`
  when using a different environment location.

The current method is in [experiments/channel_retrieval/](../experiments/channel_retrieval/)
and its full evaluation in [experiments/channel_full/](../experiments/channel_full/).
The [methods/](../methods/) directory retains earlier standalone algorithms.
Historical pipelines and protocols are available through the [archive](../docs/ARCHIVE.md).
