"""
Batch runs: a row that fails is written to the results CSV, also when no row created the output folder.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sprout_core import batch_grow  # noqa: E402
from sprout_core import batch_seeds  # noqa: E402
from sprout_core import make_adaptive_seed  # noqa: E402
from sprout_core import make_grow  # noqa: E402
from sprout_core import make_seeds  # noqa: E402

pytestmark = pytest.mark.core


def fail(**kwargs):
    raise RuntimeError("this row fails")


def batch_yaml(tmp_path, template, **changes):
    img = np.zeros((8, 8, 8), np.uint8)
    img[2:6, 2:6, 2:6] = 200
    tifffile.imwrite(tmp_path / "img.tif", img)
    tifffile.imwrite(tmp_path / "seg.tif", (img > 0).astype(np.uint8))
    rows = {"img_path": [str(tmp_path / "img.tif")]}
    if template == "make_grow.yaml":
        rows["seg_path"] = [str(tmp_path / "seg.tif")]
    pd.DataFrame(rows).to_csv(tmp_path / "input.csv", index=False)
    config = yaml.safe_load(open(ROOT / "template" / template, encoding="utf-8"))
    config.pop("img_path", None)
    config.pop("seg_path", None)
    config.update(csv_path=str(tmp_path / "input.csv"), output_folder=str(tmp_path / "out"), num_threads=1, **changes)
    yaml.safe_dump(config, open(tmp_path / "config.yaml", "w"))
    return str(tmp_path / "config.yaml")


@pytest.mark.parametrize("run, module, function, template, changes", [
    (batch_seeds.run_batch_seeds, make_seeds, "make_seeds", "make_seeds.yaml", {}),
    (batch_seeds.run_batch_adaptive_seed, make_adaptive_seed, "make_adaptive_seed_thre", "make_adaptive_seed.yaml", {}),
    (batch_grow.run_batch_grow, make_grow, "grow_mp", "make_grow.yaml",
     dict(dilation_steps=[2, 2], save_every_n_iters=5)),
], ids=["seeds", "adaptive_seed", "grow"])
def test_the_error_of_a_row_is_written(tmp_path, monkeypatch, run, module, function, template, changes):
    monkeypatch.setattr(module, function, fail)
    run(batch_yaml(tmp_path, template, thresholds=[150, 100], **changes))
    assert pd.read_csv(tmp_path / "out" / "input_results.csv")["error"].tolist() == ["this row fails"]


def test_grow_without_save_every_n_iters(tmp_path):
    config = batch_yaml(tmp_path, "make_grow.yaml", thresholds=[150, 100], dilation_steps=[2, 2])
    assert "save_every_n_iters" not in yaml.safe_load(open(config, encoding="utf-8"))   # optional
    batch_grow.run_batch_grow(config)
    results = pd.read_csv(tmp_path / "out" / "input_results.csv")
    assert "error" not in results and Path(results["final_output_path"][0]).is_file()


# --- thresholds of make_seeds in any order ----------------------------------------------------

from sprout_core import config_core  # noqa: E402
from sprout_core import sprout_core  # noqa: E402


def three_blobs():
    img = np.zeros((20, 20, 20), np.uint8)
    img[2:8, 2:8, 2:8] = 100
    img[11:17, 2:8, 2:8] = 150
    img[2:8, 11:17, 11:17] = 200
    return img


@pytest.mark.parametrize("thresholds, upper_thresholds", [
    ([100, 150, 200], None),
    ([200, 150, 100], None),
    ([150, 200, 100], None),
    ([150, 100, 200], [255, 160, 210]),
])
def test_make_seeds_takes_thresholds_in_any_order(tmp_path, thresholds, upper_thresholds):
    run = lambda ths, ups, folder: make_seeds.make_seeds(
        img=three_blobs(), thresholds=ths, upper_thresholds=ups, erosion_steps=1, segments=5,
        footprints="ball", num_threads=1, output_folder=str(tmp_path / folder), base_name="img",
        return_for_napari=True)[0]
    pairs = sorted(zip(thresholds, upper_thresholds or [None] * len(thresholds)))
    ascending = run([t for t, _ in pairs], None if upper_thresholds is None else [u for _, u in pairs], "a")
    given = run(thresholds, upper_thresholds, "b")
    assert sorted(ascending) == sorted(given) and len(given) == 2 * len(thresholds)
    for name in ascending:
        np.testing.assert_array_equal(ascending[name], given[name])


def test_upper_threshold_below_its_threshold_is_still_refused():
    with pytest.raises(ValueError, match="upper_threshold"):
        config_core.check_and_assign_thresholds([200, 100], [150, 255], check_order=False)


def test_order_is_still_checked_where_it_matters():
    # adaptive seed merges by increasing thresholds, grow and the sweep check their own order
    with pytest.raises(ValueError, match="increasing"):
        config_core.check_and_assign_thresholds([200, 100], None)
    with pytest.raises(ValueError, match="decreasing"):
        config_core.check_and_assign_thresholds([100, 200], None, reverse=True)


def test_batch_seeds_with_decreasing_thresholds_in_the_csv(tmp_path):
    # the report: a CSV row "[56899, 32513]" stopped every image with "Thresholds must be ... increasing"
    config = batch_yaml(tmp_path, "make_seeds.yaml", footprints="ball")
    data = yaml.safe_load(open(config, encoding="utf-8"))
    data.pop("thresholds")
    yaml.safe_dump(data, open(config, "w"))
    pd.DataFrame({"img_path": [str(tmp_path / "img.tif")], "thresholds": ["[150, 100]"]}).to_csv(
        tmp_path / "input.csv", index=False)
    batch_seeds.run_batch_seeds(config)
    results = pd.read_csv(tmp_path / "out" / "input_results.csv")
    assert "error" not in results
    assert len(list((tmp_path / "out" / "img" / "ball").glob("*.tif"))) == 4     # 2 thresholds x (0, 1 erosion)


# --- batch runs --------------------------------------------------------------------------------

def two_rows(tmp_path, template, first_row, **changes):
    """A batch of two images; first_row: columns of the first row only (the second row leaves them blank)."""
    config = batch_yaml(tmp_path, template, **changes)
    rows = pd.read_csv(tmp_path / "input.csv")
    tifffile.imwrite(tmp_path / "img2.tif", tifffile.imread(tmp_path / "img.tif"))
    second = rows.iloc[0].copy()
    second["img_path"] = str(tmp_path / "img2.tif")
    rows = pd.concat([rows, second.to_frame().T], ignore_index=True)
    for column, value in first_row.items():
        rows[column] = [value, None]
    rows.to_csv(tmp_path / "input.csv", index=False)
    return config


@pytest.mark.parametrize("run, module, function, outputs, template, changes", [
    (batch_seeds.run_batch_seeds, make_seeds, "make_seeds", 2, "make_seeds.yaml", {}),
    (batch_seeds.run_batch_adaptive_seed, make_adaptive_seed, "make_adaptive_seed_thre", 3, "make_adaptive_seed.yaml", {}),
    (batch_grow.run_batch_grow, make_grow, "grow_mp", 2, "make_grow.yaml", dict(dilation_steps=[2, 2], save_every_n_iters=5)),
], ids=["seeds", "adaptive_seed", "grow"])
def test_a_wrong_value_in_a_row_does_not_stop_the_batch(tmp_path, monkeypatch, run, module, function, outputs,
                                                        template, changes):
    # before, the config of a row was checked outside the try: the first wrong row ended the batch
    calls = []
    monkeypatch.setattr(module, function, lambda **kw: calls.append(kw["img_path"]) or (
        (None,) * (outputs - 1) + ({"final_output_path": "x", "output_folder": "y"},)))
    config = two_rows(tmp_path, template, {"boundary_path": "no_such_boundary.tif"}, thresholds=[150, 100], **changes)
    data = yaml.safe_load(open(config, encoding="utf-8"))
    data.pop("boundary_path", None)             # a parameter goes in the CSV or in the YAML, not both
    yaml.safe_dump(data, open(config, "w"))
    run(config)
    results = pd.read_csv(tmp_path / "out" / "input_results.csv")
    assert results["error"].notna().tolist() == [True, False]
    assert "no_such_boundary.tif" in results["error"][0]
    assert calls == [str(tmp_path / "img2.tif")]


def test_the_table_is_saved_after_every_row(tmp_path, monkeypatch):
    done = []

    def stop_at_the_second(**kwargs):
        if done:
            raise KeyboardInterrupt     # the batch stopped by hand (not caught as a failed row)
        done.append(kwargs["img_path"])
        return None, None

    monkeypatch.setattr(make_seeds, "make_seeds", stop_at_the_second)
    config = two_rows(tmp_path, "make_seeds.yaml", {})
    with pytest.raises(KeyboardInterrupt):
        batch_seeds.run_batch_seeds(config)
    results = pd.read_csv(tmp_path / "out" / "input_results.csv")
    assert results["output_folder"].notna().tolist() == [True, False]


def test_the_tiff_check_reads_no_image(tmp_path, monkeypatch):
    tifffile.imwrite(tmp_path / "img.tif", np.zeros((4, 4, 4), np.uint8))
    monkeypatch.setattr(tifffile, "imread", lambda *a, **k: pytest.fail("the whole image was read"))
    sprout_core.check_tiff_files([str(tmp_path / "img.tif")])


def test_an_empty_threshold_list_is_refused():
    config = {"img_path": __file__.replace(".py", ".tif"), "num_threads": 1, "thresholds": [],
              "erosion_steps": 1, "segments": 1, "output_folder": "x"}
    with pytest.raises(ValueError, match="at least 1"):
        config_core.validate_input_yaml(config, config_core.input_val_make_seeds)
