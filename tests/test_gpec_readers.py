"""The readers of examples/GPEC_DIIID_history_example.py on the data of tests/data/gpec/."""
from pathlib import Path

import h5py
import numpy as np
import pytest

from plasma_limits.mhd_stability.GPEC_interface import StabilityPlasmaState

GPEC_DATA = Path(__file__).parent / "data" / "gpec"
HISTORY = GPEC_DATA / "simulation_history.h5"
ARRAYS = ("R", "Z", "psi", "F", "q", "pressure")
# The g-files give 9 significant digits.
GFILE_RTOL = 1e-8


@pytest.mark.parametrize("step", [0, 1, -1])
def test_history_state_is_valid(gpec_readers, step):
    state = gpec_readers.history_state(HISTORY, step)
    assert isinstance(state, StabilityPlasmaState)
    assert state.psi.shape == (len(state.Z), len(state.R))


@pytest.mark.parametrize("case", ["case_08", "case_09", "case_14"])
def test_geqdsk_state_is_valid(gpec_readers, case):
    state = gpec_readers.geqdsk_state(GPEC_DATA / f"{case}.geqdsk")
    assert isinstance(state, StabilityPlasmaState)
    assert state.psi.shape == (len(state.Z), len(state.R))


def test_history_profiles_are_on_a_uniform_psi_N_grid():
    with h5py.File(HISTORY, "r") as f:
        psi_N = f["history/state/eqdsk_data_psix_out"][:]
    for row in psi_N:
        np.testing.assert_allclose(row, np.linspace(0.0, 1.0, len(row)), rtol=0, atol=1e-12)


@pytest.mark.parametrize("step, case", [(0, "case_08"), (1, "case_09")])
def test_history_state_agrees_with_its_geqdsk(gpec_readers, step, case):
    history = gpec_readers.history_state(HISTORY, step)
    gfile = gpec_readers.geqdsk_state(GPEC_DATA / f"{case}.geqdsk")
    for name in ARRAYS:
        b = getattr(gfile, name)
        np.testing.assert_allclose(getattr(history, name), b, rtol=GFILE_RTOL,
                                   atol=GFILE_RTOL * np.abs(b).max(), err_msg=name)
    span = abs(gfile.psi_boundary - gfile.psi_axis)
    for name in ("psi_axis", "psi_boundary"):
        assert getattr(history, name) == pytest.approx(getattr(gfile, name), rel=0, abs=GFILE_RTOL * span)
    # The history gives the physical Ip; the NSFsim g-file gives the Ip of the library frame (> 0).
    assert gfile.Ip > 0
    assert history.Ip == pytest.approx(-gfile.Ip, rel=GFILE_RTOL)
