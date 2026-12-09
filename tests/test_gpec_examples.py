"""The GPEC examples run as scripts and write no file."""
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
