# Graph animation assets

The three GIFs are 700 × 600 playback copies of editable 350 × 300 SVG diagrams. Each loop lasts eight seconds. Matching PNG files show the final state. `build_diagrams.py` defines node positions, edge roles and frame timing.

- Green fill: benign prediction. Red fill: fraud prediction. Blue nodes: injected attack nodes.
- A permanent red ring marks each target’s true fraud label, including after its prediction turns green.
- Third diagram: green TRAIN circle and red TRAIN diamond represent the two known TRAIN classes. Gold dashed lines represent alternatives under comparison. Purple lines mark the two selected replacements. Direct target attachments remain blue throughout.
- Each illustrated candidate slot carries one edge for readability. The implemented method may replace at most two slots, and a slot may carry multiple edges. The example shows a possible successful outcome, not a measured case or a guarantee.

Rebuild with:

```sh
uv run --no-project --with pillow --with resvg-py python docs/slides/MonTi/assets/build_diagrams.py
```

Slide 6 reuses the injection and retrieval storyboards in a dark palette:
`06_author_initial_attack` and `06_author_corrected_attack` each include GIF,
PNG and editable SVG versions. Their geometry and timing match the original
diagrams; the author checkpoint icon and stage labels are editable Bento shapes.
Regenerate these variants from any working directory with:

```sh
uv run --no-project --with pillow --with resvg-py python /path/to/MonTi/assets/build_author_diagrams.py
```
