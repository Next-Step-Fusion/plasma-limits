"""load_gpec: the errors before Julia starts (fast) and a real load (slow)."""
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from plasma_limits.mhd_stability import GPEC_interface
from plasma_limits.mhd_stability.GPEC_interface import GPECModel, _warm_up_state, load_gpec

CASE_08 = Path(__file__).parent / "data" / "gpec" / "case_08.geqdsk"
HISTORY = CASE_08.with_name("simulation_history.h5")


def test_no_submodule_raises_before_juliapkg_import(monkeypatch):
    monkeypatch.setattr(GPEC_interface, "GPEC_ROOT", None)
    monkeypatch.setitem(sys.modules, "juliapkg", None)  # an import of juliapkg now raises ImportError
    with pytest.raises(RuntimeError, match="git submodule update --init dependencies/GPEC"):
        load_gpec()


def test_first_load_after_julia_start_raises(monkeypatch, tmp_path):
    added = []

    def resolve(dry_run=False):
        assert dry_run, "load_gpec must not resolve while Julia runs"
        return False

    juliapkg = SimpleNamespace(add=lambda *args, **kwargs: added.append((args, kwargs)), resolve=resolve)
    monkeypatch.setattr(GPEC_interface, "GPEC_ROOT", tmp_path)
    monkeypatch.setitem(sys.modules, "juliapkg", juliapkg)
    monkeypatch.setitem(sys.modules, "juliacall", SimpleNamespace())
    with pytest.raises(RuntimeError, match="new process before Julia starts"):
        load_gpec()
    assert added == [(("GeneralizedPerturbedEquilibrium", "462872dd-e066-4d2e-b993-6468b5239634"),
                      {"path": str(tmp_path), "dev": True})]


def test_warm_up_state_is_case_08(gpec_readers):
    state, expected = _warm_up_state(), gpec_readers.geqdsk_state(CASE_08)
    for name in ("R", "Z", "psi", "F", "q", "pressure"):
        np.testing.assert_array_equal(getattr(state, name), getattr(expected, name), err_msg=name)
    for name in ("psi_axis", "psi_boundary", "Ip"):
        assert getattr(state, name) == getattr(expected, name)
        assert type(getattr(state, name)) is float
    history = gpec_readers.history_state(HISTORY, 0)  # the warm-up also compiles the Delta_crit path
    for name in ("psi_N_kinetic", "ne", "Te", "Ti", "omega_E", "Z_eff"):
        np.testing.assert_array_equal(getattr(state, name), getattr(history, name), err_msg=name)


@pytest.mark.slow
def test_load_gpec():
    model = load_gpec()
    assert isinstance(model, GPECModel)
    revision = subprocess.run(["git", "-C", str(GPEC_interface.GPEC_ROOT), "describe", "--always", "--tags",
                               "--dirty"], capture_output=True, text=True, check=True).stdout.strip()
    assert model.provenance == {"gpec_revision": revision,
                                "julia_version": model.provenance["julia_version"],
                                "julia_threads": model.provenance["julia_threads"]}
    assert model.provenance["julia_version"].startswith("1.11")
    assert model.provenance["julia_threads"] >= 1
    assert hasattr(model.gpec, "PlasmaEquilibrium")
