"""The GPEC examples run as scripts and write no file."""
import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest

from plasma_limits.mhd_stability.GPEC_interface import GPEC_ROOT

EXAMPLES_DIR = Path(__file__).parents[1] / "examples"


def _submodule_status():
    out = subprocess.run(["git", "-C", str(GPEC_ROOT), "status", "--porcelain"],
                         capture_output=True, text=True, check=True)
    return out.stdout


@pytest.mark.slow
@pytest.mark.parametrize("name, prefix, verdicts", [("history", "step ", ["stable", "unstable", "stable"]),
                                                    ("geqdsk", "case_", ["stable", "unstable", "unstable"])])
def test_example_runs(tmp_path, name, prefix, verdicts):
    status_before = _submodule_status()
    run = subprocess.run([sys.executable, str(EXAMPLES_DIR / f"GPEC_DIIID_{name}_example.py")], cwd=tmp_path,
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-3000:]
    assert [line.split(":")[1].split(",")[0].strip() for line in run.stdout.splitlines()
            if line.startswith(prefix)] == verdicts
    assert list(tmp_path.iterdir()) == []
    assert _submodule_status() == status_before


@pytest.mark.slow
def test_beta_scan_example(tmp_path):
    status_before = _submodule_status()
    run = subprocess.run([sys.executable, str(EXAMPLES_DIR / "GPEC_DIIID_beta_scan_example.py")], cwd=tmp_path,
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-3000:]
    limits = {match[1]: (float(match[2]), match[3], match[4]) for match in
              re.finditer(r"^(\w+) limit: beta_N ([\d.]+), between (\w+) and (\w+);", run.stdout, re.MULTILINE)}
    # PR #5 at GPEC f3dac441 (tests/data/gpec/reference/summary.json); TASK.md Step 1.19 analysis
    assert limits.keys() == {"nsfsim", "tokamaker"}
    assert limits["nsfsim"] == (pytest.approx(2.255849, rel=1e-2), "case_08", "case_09")
    assert limits["tokamaker"] == (pytest.approx(2.325320, rel=1e-2), "case_05", "case_06")
    assert list(tmp_path.iterdir()) == []
    assert _submodule_status() == status_before


@pytest.mark.slow
def test_resolution_check_example(tmp_path):
    run = subprocess.run([sys.executable, str(EXAMPLES_DIR / "GPEC_DIIID_resolution_check_example.py")], cwd=tmp_path,
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-3000:]
    checks = {match[1]: (float(match[2]), match[3]) for match in
              re.finditer(r"^(\w+) resolution: spread (\S+), (\w+)$", run.stdout, re.MULTILINE)}
    assert checks.keys() == {"nsfsim", "tokamaker"}
    assert all(status == "passed" and spread < 0.01 for spread, status in checks.values()), checks
    assert list(tmp_path.iterdir()) == []


@pytest.mark.slow
def test_tokamaker_example(tmp_path):
    # find_spec, not import: an imported OpenFUSIONToolkit wheel stops Julia from loading in this process.
    if importlib.util.find_spec("OpenFUSIONToolkit") is None:
        pytest.skip("TokaMaker is in the optional dependency group tokamaker")
    run = subprocess.run([sys.executable, str(EXAMPLES_DIR / "GPEC_TokaMaker_example.py")], cwd=tmp_path,
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-3000:]
    limits = {match[1]: (float(match[2]), match[3], match[4]) for match in re.finditer(
        r"^(no wall|wall) limit: beta_N (\S+), between fraction (\S+) and (\S+);", run.stdout, re.MULTILINE)}
    # OpenFUSIONToolkit 26.9 (PyPI), GPEC d2b9602; the PR #2 notebook gave 2.34 and 3.45
    assert limits == {"no wall": (pytest.approx(2.3253, rel=1e-3), "1.46", "1.57"),
                      "wall": (pytest.approx(3.6102, rel=1e-3), "2.20", "2.40")}
    tearing = {match[1]: tuple(float(v) for v in match.groups()[1:]) for match in re.finditer(
        r"^(no wall|wall) fraction 1\.00: stable, .*, 2/1 delta_prime_rs (\S+), delta_crit (\S+), delta_eff (\S+)$",
        run.stdout, re.MULTILINE)}
    # 2/1 Delta' per r_s, Delta_crit, Delta_eff; TokaMaker on one thread, so the values repeat exactly
    assert tearing == {"no wall": pytest.approx((8.02, 19.92, -11.90), rel=1e-3),
                       "wall": pytest.approx((5.06, 19.92, -14.86), rel=1e-3)}
    assert list(tmp_path.iterdir()) == []
