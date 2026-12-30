"""Smoke tests for the reference-data fixtures in conftest.py, the files in tests/data/ and examples/DIIID/."""
import hashlib
import json
import subprocess
import sys
import textwrap
import tomllib
from pathlib import Path

import h5py
import numpy as np

PLAIN_SCALARS = (np.generic, bool, int, float, complex, str, type(None))
ARC_REFERENCE = Path(__file__).parent / "data" / "arc_reference.npy"
DIIID_DIR = Path(__file__).parents[1] / "examples" / "DIIID"


def _leaves(obj, path="d"):
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield from _leaves(value, f"{path}[{key!r}]")
    elif isinstance(obj, (list, tuple)):
        for i, value in enumerate(obj):
            yield from _leaves(value, f"{path}[{i}]")
    else:
        yield path, obj


def test_ref_eq_grid(ref_eq):
    assert ref_eq["psirz"].shape == (129, 129)
    assert ref_eq["rzout"].shape == (102, 2)


def test_arc_reference_is_plain(ref_arc):
    for path, leaf in _leaves(ref_arc):
        if isinstance(leaf, np.ndarray):
            assert leaf.dtype != object, path
        else:
            assert isinstance(leaf, PLAIN_SCALARS), f"{path}: {type(leaf)}"


def test_arc_reference_loads_with_numpy_only():
    """Loading arc_reference.npy must not import Julia or ESCAPE."""
    code = textwrap.dedent(f"""
        import json, sys
        import numpy as np
        d = np.load({str(ARC_REFERENCE)!r}, allow_pickle=True).item()
        print(json.dumps(dict(
            loaded=[m for m in ("juliacall", "escape") if m in sys.modules],
            has_state="state" in d,
        )))
    """)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    result = json.loads(out.stdout)
    assert result["loaded"] == []
    assert result["has_state"]


def test_tokamaker_family_matches_its_manifest():
    points = tomllib.loads((DIIID_DIR / "inputs" / "tokamaker.toml").read_text())["points"]
    assert [point["id"] for point in points] == [f"case_{i:02d}" for i in range(1, 9)]
    for point in points:
        equilibrium = (DIIID_DIR / point["equilibrium"]).read_bytes()
        assert hashlib.sha256(equilibrium).hexdigest() == point["sha256"], point["id"]
        assert (DIIID_DIR / point["kinetics"]).is_file(), point["id"]


def test_nsfsim_history_matches_its_manifest():
    manifest = tomllib.loads((DIIID_DIR / "inputs" / "nsfsim.toml").read_text())
    history = DIIID_DIR / manifest["history"]
    assert hashlib.sha256(history.read_bytes()).hexdigest() == manifest["sha256"]
    points = manifest["points"]
    assert [point["step"] for point in points] == list(range(14))
    assert [point["id"] for point in points] == [f"step_{i:02d}" for i in range(14)]
    with h5py.File(history, "r") as f:
        state = f["history/state"]
        assert state["beta_N"][:].tolist() == [point["producer_beta_n"] for point in points]
        assert np.ptp(state["plasma_current"][:]) == 0
        density = f["history/control_act/deuteron_density_profile"][:]
        multipliers = np.array([point["multiplier"] for point in points])
        np.testing.assert_allclose(density, np.outer(multipliers, density[0]), rtol=1e-12)
        assert np.all(np.abs(np.diff(state["psi"][:], axis=0)).max(axis=(1, 2)) > 0)
