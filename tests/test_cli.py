"""
The sprout command: --template writes the YAML of a step here (no clone needed), and a mistake gets
a short message that says where to look, not a traceback.
"""
import locale
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import tifffile

from test_checks import environment

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = ROOT / "template"
DOCS = "https://github.com/EchanHe/SPROUT"


def sprout(tmp_path, *args, env=None):
    return subprocess.run([sys.executable, str(ROOT / "sprout.py"), *args], cwd=tmp_path,
                          env=env or environment(tmp_path),
                          capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)


@pytest.mark.core
@pytest.mark.parametrize("step, name", [("seeds", "make_seeds.yaml"), ("adaptive_seed", "make_adaptive_seed.yaml"),
                                        ("sweep_adaptive", "sweep_adaptive_seed.yaml"), ("grow", "make_grow.yaml"),
                                        ("nninteractive", "nninteractive_predict.yaml"), ("sam", "sam_predict.yaml")])
def test_template_writes_the_yaml_of_the_step(tmp_path, step, name):
    r = sprout(tmp_path, "--template", step)
    assert r.returncode == 0, r.stdout + r.stderr
    assert (tmp_path / name).read_bytes() == (TEMPLATES / name).read_bytes()
    assert name in r.stdout


@pytest.mark.core
@pytest.mark.parametrize("step, name, csv", [("seeds", "batch_seeds.yaml", "seeds_input.csv"),
                                             ("adaptive_seed", "batch_adaptive_seed.yaml", "seeds_input.csv"),
                                             ("sweep_adaptive", "batch_sweep_adaptive_seed.yaml",
                                              "sweep_adaptive_seeds_input.csv"),
                                             ("grow", "batch_grow.yaml", "grow_input.csv"),
                                             ("nninteractive", "batch_nninteractive.yaml", "nninteractive_input.csv"),
                                             ("sam", "batch_sam.yaml", "sam_input.csv")])
def test_batch_template_writes_the_yaml_and_its_csv_side_by_side(tmp_path, step, name, csv):
    r = sprout(tmp_path, "--template", step, "--batch")
    assert r.returncode == 0, r.stdout + r.stderr
    assert f'csv_path: "./{csv}"' in (tmp_path / name).read_text(encoding="utf-8")
    assert (tmp_path / csv).read_bytes() == (TEMPLATES / csv).read_bytes()


@pytest.mark.core
def test_template_does_not_overwrite_a_file(tmp_path):
    (tmp_path / "make_seeds.yaml").write_text("mine", encoding="utf-8")
    r = sprout(tmp_path, "--template", "seeds")
    assert r.returncode == 1 and "Traceback" not in r.stderr
    assert (tmp_path / "make_seeds.yaml").read_text(encoding="utf-8") == "mine"


@pytest.mark.core
@pytest.mark.parametrize("args, says", [(["--seeds", "--config", "missing.yaml"], "sprout --template seeds"),
                                        (["--grow", "--config", "grow.txt"], ".yaml"),
                                        (["--seeds"], "--config"),
                                        ([], DOCS),
                                        (["--template", "segment"], "invalid choice")],
                         ids=["missing", "not yaml", "no config", "no step", "unknown step"])
def test_a_mistake_gets_a_short_message(tmp_path, args, says):
    r = sprout(tmp_path, *args)
    out = (r.stdout + r.stderr).strip()
    assert r.returncode != 0 and "Traceback" not in out and says in out, out
    assert len(out.splitlines()) <= 2, out


@pytest.mark.core
def test_help_says_where_the_templates_and_docs_are(tmp_path):
    r = sprout(tmp_path, "--help")
    assert r.returncode == 0 and "sprout --template" in r.stdout and DOCS in r.stdout


@pytest.mark.core
def test_batch_templates_that_share_a_csv(tmp_path):
    """Batch seeds and batch adaptive seed have the same CSV: the second template keeps the one that is here."""
    assert sprout(tmp_path, "--template", "seeds", "--batch").returncode == 0
    (tmp_path / "seeds_input.csv").write_text("mine", encoding="utf-8")
    r = sprout(tmp_path, "--template", "adaptive_seed", "--batch")
    assert r.returncode == 0 and (tmp_path / "batch_adaptive_seed.yaml").is_file(), r.stdout + r.stderr
    assert (tmp_path / "seeds_input.csv").read_text(encoding="utf-8") == "mine" and "kept" in r.stdout
    assert sprout(tmp_path, "--template", "adaptive_seed", "--batch").returncode == 1      # its YAML is here now


@pytest.mark.core
def test_a_wrong_config_gets_its_errors_without_a_traceback(tmp_path):
    (tmp_path / "seeds.yaml").write_text("img_path: no_such.tif\nthresholds: [1]\n", encoding="utf-8")
    r = sprout(tmp_path, "--seeds", "--config", "seeds.yaml")
    out = r.stdout + r.stderr
    assert r.returncode == 1 and "Traceback" not in out, out
    assert "non-existing path: no_such.tif" in out and "Missing required parameter: 'segments'" in out, out
    assert DOCS in out


SEEDS = """img_path: "{img}"
output_folder: "{out}"
num_threads: 1
thresholds: [1]
erosion_steps: 0
segments: 2
footprints: "ball"
"""


@pytest.mark.core
def test_paths_that_are_not_ascii(tmp_path):
    """A UTF-8 config with such paths runs, and so does its used_config.yaml, on a computer whose own encoding
    is another one and with the output in a pipe (Windows read the YAML as cp1252 and could not print the path)."""
    folder = tmp_path / "データ_数据"
    folder.mkdir()
    img = np.zeros((6, 6, 6), np.uint8)
    img[1:3, 1:3, 1:3] = 5
    tifffile.imwrite(folder / "img.tif", img)
    (tmp_path / "seeds.yaml").write_text(SEEDS.format(img="./データ_数据/img.tif", out="./データ_数据/結果"),
                                         encoding="utf-8")
    env = environment(tmp_path)
    del env["PYTHONUTF8"], env["PYTHONIOENCODING"]           # as a user's shell
    r = sprout(tmp_path, "--seeds", "--config", "seeds.yaml", env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    used = folder / "結果" / "img" / "used_config.yaml"
    assert "データ_数据" in used.read_text(encoding="utf-8")
    r = sprout(tmp_path, "--seeds", "--config", str(used), env=env)
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.core
def test_a_yaml_in_the_encoding_of_this_computer_is_still_read(tmp_path):
    encoding = locale.getpreferredencoding(False)
    if encoding.lower().replace("-", "") in ("utf8", "utf8sig"):
        pytest.skip("this computer's encoding is UTF-8")
    sys.path.insert(0, str(ROOT))
    from sprout_core import config_core
    try:
        raw = "output_folder: café".encode(encoding)
    except UnicodeEncodeError:
        pytest.skip(f"{encoding} has no é")
    (tmp_path / "old.yaml").write_bytes(raw)
    assert config_core.load_yaml(tmp_path / "old.yaml") == {"output_folder": "café"}
