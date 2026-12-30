"""The readers of the GPEC DIII-D examples on the data of tests/data/gpec/."""
import dataclasses
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from plasma_limits.mhd_stability.GPEC_interface import RationalSurface, StabilityPlasmaState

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


@pytest.mark.parametrize("step", [0, 1, -1])
def test_history_state_has_kinetic_profiles(gpec_readers, step):
    state = gpec_readers.history_state(HISTORY, step)
    assert state.psi_N_kinetic.shape == (24,)
    np.testing.assert_allclose(state.psi_N_kinetic[[0, -1]], [0.0, 1.0], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(state.Z_eff, 1.5)
    np.testing.assert_array_equal(state.omega_E, 0.0)


def test_history_kinetic_units(gpec_readers):
    state = gpec_readers.history_state(HISTORY, 0)
    assert state.psi_N_kinetic[10] == pytest.approx(0.426723, rel=1e-5)  # from psi_profile, not rho_tor (0.51957)
    assert state.ne[0] == pytest.approx(14.853599e19, rel=1e-6)  # m^-3
    assert state.Te[0] == pytest.approx(2.6744, rel=1e-4)  # keV
    assert state.Ti[0] == pytest.approx(2.6744, rel=1e-4)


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


def test_tearing_2_1_without_a_2_1_surface(gpec_readers):
    assert gpec_readers.tearing_2_1(SimpleNamespace(surfaces=lambda m, n: ())) == "2/1 n/a"


def test_tearing_2_1(gpec_readers):
    surface_2_1 = RationalSurface(m=2, n=1, psi_N=0.63, q=2.0, r_s=0.5, delta_prime=358.8,
                                  delta_prime_rs=315.37, delta_crit=27.66, delta_eff=287.71)
    text = gpec_readers.tearing_2_1(SimpleNamespace(surfaces=lambda m, n: {(2, 1): (surface_2_1,)}[m, n]))
    assert text == "2/1 delta_prime_rs +315.37, delta_crit +27.66, delta_eff +287.71"


def test_tearing_2_1_with_two_2_1_surfaces(gpec_readers):
    inner = RationalSurface(m=2, n=1, psi_N=0.217, q=2.0, r_s=0.3, delta_prime=0.1, delta_prime_rs=0.08,
                            delta_crit=None, delta_eff=None)
    outer = dataclasses.replace(inner, psi_N=0.624, delta_prime_rs=-13.35, delta_crit=20.0, delta_eff=-33.35)
    text = gpec_readers.tearing_2_1(SimpleNamespace(surfaces=lambda m, n: (inner, outer)))
    assert text == ("2/1 at psi_N 0.217 delta_prime_rs +0.08, delta_crit n/a, delta_eff n/a; "
                    "2/1 at psi_N 0.624 delta_prime_rs -13.35, delta_crit +20.00, delta_eff -33.35")
