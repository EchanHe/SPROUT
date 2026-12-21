# Changelog

## 1.2.0 (2026-12-21)

### New
- `sprout --template <step>` (add `--batch`) writes the YAML template of a step into the current folder: no clone needed.
- Template for batch nnInteractive (`template/batch_nninteractive.yaml`).
- napari Seeds, the two sweep methods: **Direction** (strict to loose, loose to strict, or both, the YAML's `direction`; napari always ran strict to loose; the row is shown for these two methods only), and **Save mid results** works (it was greyed out): the seeds after each step are written to `intermediate/<direction>/after_step_NNN.tif`, as with `save_every_iter` in the YAML, and added as layers.

### Results that change
- napari Sweep with a boundary (no ROI) gave wrong seeds in 1.1.0; it now gives the YAML result.
- napari Edit > Merge: ids above 255 no longer wrap in a uint8 layer.
- Sweep loose to strict: a seed whose region is left out of a step (as by `segments`) and comes back later splits again; its later splits were dropped.
- Sweep (YAML): regions that touch only at a corner are one region, as in napari and everywhere in SPROUT (a YAML without `connectivity` split them when each step had one region). The `connectivity` option is removed; a config with `connectivity: 3` (1.1.0's template had it) still runs, with a note: it is what SPROUT does now.
- Python: `make_adaptive_seed_ero` and `make_adaptive_seed_thre` have the YAML defaults: `min_size` 1, `min_split_ratio` 0, `save_every_iter` True (were 5, 0.01 and False). YAML and napari runs do not change.
- Adaptive seed: a region splits only into two or more parts that count (at least `min_size` voxels and more than `min_split_ratio` of it); otherwise it keeps its shape. Specks no longer shrink a seed or make a thin part disappear. With the defaults (`min_size` 1, `min_split_ratio` 0) the results do not change. `adaptive_seed_steps.csv` has no `shrunk` and `dropped` columns (now always 0).

### Changed
- Seeds: thresholds in any order (each threshold makes its own seeds); a decreasing list such as `[56899, 32513]` was refused. The batch seeds template showed one.
- Batch runs: a row with a wrong value in its config is written to its `error` cell and the next image runs (it ended the batch); the error is printed with its traceback; the results table is saved after every image, and a summary says how many failed. The TIFF check before a batch reads only the file headers.
- napari: layers of another shape are greyed out, "(shape mismatch)", in Seeds, Grow, Prompt (AI) and Edit > Merge, and Import YAML does not pick them.
- napari Edit > Merge: rows Into / Add / Added IDs (Keep, Shift up).
- `sprout`: a missing config or option, or a wrong value in the config, gives a short message and where to find templates and docs, not a traceback.
- Templates: batch adaptive seed has the `min_size` and `min_split_ratio` of the single one (1 and 0, were 5 and 0.01); nnInteractive `default_method` is `random`, as in the docs and napari (was `grid`).
- Every result folder has `used_config.yaml`: all parameters of the run, the defaults filled in, and the SPROUT version; it is also a config that runs it again. It replaces `config_<time>.yaml`.
- Output files have fixed names: a run into a folder with results overwrites them (a warning says so) instead of adding files with a time in the name (`seed_log.json`; batch tables are `<output_folder>/<csv name>_results.csv`, also for SAM and nnInteractive, which wrote them next to the CSV). Adaptive seed no longer writes `output_dict_<time>.csv`: `adaptive_seed_regions.csv` and `adaptive_seed_steps.csv` hold the same.
- Docs: cite the paper in *Nature Communications* (2026, doi:10.1038/s41467-026-80285-2), not the bioRxiv preprint; `CITATION.cff` has it as the preferred citation.
- Seeds: with one footprint for every erosion step given as a list (`["ball", "ball"]`, and what napari sends for one footprint row), the folder and the napari layers are named after it (`ball`), not `custom_footprints`. A list of different footprints is still `custom_footprints`.
- nnInteractive not installed: the message in the Prompt (AI) tab and of `sprout --prompt --nninteractive` starts with the Python environment that is running, and gives `pip install "sprout-seg[ai]"`.
- nnInteractive weights: the docs give the download command (`nninteractive-download-model`, [Model weights](docs/config_nninteractive.md#model-weights)); in the Prompt (AI) tab, **Load** with an empty **Weights** uses the newest model that command saved, or says how to get one.
- napari Prompt (AI): the run button is **Run checked classes** (was Run checked).
- napari Seeds: **Save mid results** is greyed out for Original, which has no steps.
- napari **Import YAML** (Seeds, Grow) sets the parameters only: the Threshold Preview keeps its range (it moved to the first threshold row, which added a preview layer when Live was on).
- Docs: one tutorial video of version 1.2, [SPROUT in napari](https://www.youtube.com/watch?v=0XosDOSerM0), replaces the links to the videos of 1.0; the napari quickstart shows the current interface.
- Docs: memory and speed by scan size ([docs/performance.md](docs/performance.md), and Computer requirements in the README).
- Docs: the output files of seeds and growth; the four footprints that seeds use when `footprints` is not set.
- Adaptive seed: `adaptive_seed_regions.csv` has the columns of the sweep's `sweep_regions.csv`, so it also says when each seed ended: `last_step`, `ended` (`disappeared` or `reached the end`), `at_step`. `threshold` / `erosion` is now `first_threshold` / `first_erosion`; a setting that is the same at every step (as `upper`) has no column.
- Less memory, the same results: seeds about half (60 % less on 4 threads), classic adaptive seed about a third, sweep about a quarter. Labels are uint16 when they fit, a step's labels are freed before the next step, and sweep keeps its steps in uint8 in memory (the step files stay uint16). A noisy scan, with more than 65535 components in a step, is labelled once per step in int32 as before (int32 also above 2,147 million voxels, was int64).
- Sweep with `memory_limit_gb`: the combine keeps one step in memory at a time and renumbers the seeds in place, 35–45 % less memory at its peak, the same time (a 935-million-voxel scan with an 8 GB limit used 10.8 GB; now 5.8 strict to loose, 7.2 loose to strict). The least limit that works is about 7 bytes per voxel; the docs say so.
- Sweep (YAML): `FINAL_sweep_seed.tif` and `after_step_NNN.tif` are uint16 when the ids fit, as the napari layer (were uint32); the values are the same. Growth from them reads half the memory.
- Grow is 10–20 % faster: the labels' bounding boxes are kept up to date instead of found again in every iteration.
- Classic adaptive seed: `num_threads` is not needed (it has run on one thread since 1.1.0, faster than it was on many). An older config that has it still runs, with a note; the templates, `used_config.yaml` and the docs leave it out, and napari greys Threads for it.
- Classic adaptive seed (erosion): the first step's intermediate seed (`INTER_..._ero_0.tif`, and its napari layer) is uint16 like the other steps (was int32); the values are the same.

### Fixed
- napari Seeds **Export YAML** runs from the command line: it has the parameters of its method's command only, no boundary is `null`, and its first line gives the command (`# napari-sprout Seeds, Sweep (Thresholds). Run: sprout --sweep_adaptive --config <file>`; Grow has that line too). The command refused an export: `seed_method` and the advanced parameters of other methods were unsupported, and no boundary was written as the text `None`. A seeds config may now have `seed_method`; the command of another method refuses it.
- napari **Import YAML** (Seeds, Grow) of the `used_config.yaml` of a napari run, whose paths are `null`: the selected layers stay (it said "Input image 'None' not found in current layers"). Seeds picks the method of a config without `seed_method` (a `used_config.yaml`, a template) from its parameters; the method stayed as it was.
- A config with a path that is not ASCII (a folder with a Chinese or Japanese name, for example) could not be read on Windows, and neither could the `used_config.yaml` of such a run, also by Import YAML in napari. Configs are read as UTF-8. With the output of `sprout` sent to a file, such a path no longer stops the run.
- `sprout --template adaptive_seed --batch` wrote nothing in a folder with the batch seeds template (they share `seeds_input.csv`): it writes its YAML and keeps the CSV.
- Docs: meshes are made with `python -m sprout_core.make_mesh <config>` (not `python make_mesh.py`, gone since 1.1.0), and `template/make_mesh.yaml` runs on the grow result of the demo. The Avizo and ImageJ scripts are in `plugins/`.
- The batch sweep template's CSV (`sweep_adaptive_seeds_input.csv`) was missing.
- `sprout --grow` without matplotlib (`pip install sprout-seg`) failed after writing its results: the plot is now left out, with a note. The plot is `grow_log_<name>.png` (was `.csv.png`).

## 1.1.0 (2026-11-10)

### New
- **pip install**: `pip install "napari-sprout[all]"` (plugin, napari and Qt) or `pip install sprout-seg` (command line only). Extras: `sprout-seg[ai]` (nnInteractive), `sprout-seg[mesh]`.
- The `sprout` command works in any folder (`python sprout.py` still works in a clone).
- napari: **Prompt (AI)** tab: seeds → nnInteractive (2.6, or 1.1.3), as scribbles or points.
- napari: **ROI & Boundary** tab: run any tab inside a region of interest; make boundary masks (top-hat).
- napari: Threshold Preview; progress and Stop for Seeds, Grow and Boundary.
- YAML: `seed` (nnInteractive pipeline, default 0); `prune_every_iter` (adaptive seed).
- **Sweep adaptive seed** (`--sweep_adaptive`, napari Seeds tab `Sweep (Erosion)` / `Sweep (Thresholds)`): one seed per threshold or erosion step, combined into `FINAL_sweep_seed.tif`, with `sweep_regions.csv` and `sweep_steps.csv`. See `docs/config_sweep_adaptive_seed.md`.
- Adaptive seed: `adaptive_seed_regions.csv` and `adaptive_seed_steps.csv` say how each seed began and what each step did (same seeds).
- Float images: decimal thresholds in seeds, adaptive seed, sweep and grow, in the YAML and in napari, for example on probability maps.
- Sweep: `memory_limit_gb` caps the memory of large scans (steps on disk, fewer threads; same result).

### Results that change
- Grow: multi-threaded runs give the single-thread result; seed voxels outside the allowed range do not grow.
- Label dtype follows the largest id (ids above 255 no longer wrap and merge).
- `cube` / `square` footprints: size is the radius (cube erosion had no effect).
- Adaptive seed: deterministic id order; the boundary also applies in threshold mode.
- nnInteractive pipeline: fixed random seed (earlier runs were not reproducible).
- napari Edit: "Split all" + "Sort by size" now splits every region.
- Grow: `touch_rule: overwrite` stays inside the threshold (it left a one-voxel ring outside).
- A non-integer threshold is no longer cut: 150.7 was 150.

### Changed
- napari: Edit "all regions" operations are much faster; Undo restores the layer it changed.
- napari: result layers are at least uint16; files keep the smallest dtype.
- napari: the old Prompts and Load docks were removed.
- napari: Edit and Label Mapping results keep the scale and translate of their layer.
- napari: Seeds and Grow Export write the file of a layer, and Import finds the layer by it.
- Adaptive seed is much faster with many seeds, with the same results.
- Adaptive seed is about 2x faster on large scans with small seeds, with the same results.
- A footprint for the other dimension is an error (it did nothing). A negative label id is an error (it wrapped around).
- `num_threads` above the CPU cores falls back to the cores, with a warning (it was an error).
- `make_*.py` and `batch_*.py` moved into `sprout_core/` (`from sprout_core import make_seeds`); `python make_seeds.py` no longer runs, use `sprout` or `python sprout.py`.
- The plugin folder is `napari-sprout/` (was `napari_sprout/`); the plugin no longer edits `sys.path`.
- open3d is no longer listed (no code used it).
- Works with numpy 2, pandas 3, scikit-image 0.26 and napari 0.10 (Qt6). Erosion and dilation use scipy (scikit-image removes `binary_erosion`, `cube` and others), with the same results.

## 1.0.0 (2026-10-15)
First release.
