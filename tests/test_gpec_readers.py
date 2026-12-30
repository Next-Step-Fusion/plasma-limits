"""The readers of the GPEC DIII-D examples on the data of examples/DIIID/."""
import dataclasses
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from freeqdsk import geqdsk

from plasma_limits.mhd_stability.GPEC_interface import RationalSurface, StabilityPlasmaState

INPUTS = Path(__file__).parents[1] / "examples" / "DIIID" / "inputs"
HISTORY = INPUTS / "nsfsim" / "simulation_history.h5"
ELEMENTARY_CHARGE = 1.602176634e-19


def _assert_psi_axis_is_at(state, R_axis, Z_axis):
    """The grid point where psi is nearest to psi_axis is less than one grid step from the axis."""
    i_Z, i_R = np.unravel_index(np.argmin(np.abs(state.psi - state.psi_axis)), state.psi.shape)
    assert state.R[i_R] == pytest.approx(R_axis, abs=state.R[1] - state.R[0])
    assert state.Z[i_Z] == pytest.approx(Z_axis, abs=state.Z[1] - state.Z[0])


@pytest.mark.parametrize("step", [7, 13, -1])
def test_history_state_is_valid(gpec_readers, step):
    state = gpec_readers.history_state(HISTORY, step)
    assert isinstance(state, StabilityPlasmaState)
    assert state.psi.shape == (len(state.Z), len(state.R))
    with h5py.File(HISTORY, "r") as f:
        _assert_psi_axis_is_at(state, *f["history/state/magnetic_center"][step])
        assert state.Ip == f["history/state/plasma_current"][step] < 0


@pytest.mark.parametrize("step", [7, 13])
def test_history_state_ends_at_the_nsfsim_boundary(gpec_readers, step):
    state = gpec_readers.history_state(HISTORY, step)
    with h5py.File(HISTORY, "r") as f:
        axis, boundary, separatrix = (f[f"history/state/psi_{name}"][step] for name in
                                      ("axis", "boundary", "separatrix"))
    assert state.psi_boundary == pytest.approx(boundary / (2 * np.pi), rel=1e-12)
    assert (boundary - axis) / (separatrix - axis) == pytest.approx(0.995, abs=1e-6)
    # NSFsim's MHD pressure is n_e (T_e + T_i); the last kinetic point is on the boundary.
    transport_pressure = state.ne[-1] * (state.Te[-1] + state.Ti[-1]) * 1000 * ELEMENTARY_CHARGE  # keV -> J
    assert state.pressure[-1] == pytest.approx(transport_pressure, rel=2e-3)


@pytest.mark.parametrize("step", [7, 13, -1])
def test_history_state_has_kinetic_profiles(gpec_readers, step):
    state = gpec_readers.history_state(HISTORY, step)
    assert state.psi_N_kinetic.shape == (24,)
    np.testing.assert_allclose(state.psi_N_kinetic[[0, -1]], [0.0, 1.0], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(state.Z_eff, 1.5)
    np.testing.assert_array_equal(state.omega_E, 0.0)


def test_history_kinetic_units(gpec_readers):
    state = gpec_readers.history_state(HISTORY, 7)
    assert state.psi_N_kinetic[10] == pytest.approx(0.427642, rel=1e-5)  # from psi_profile, not rho_tor (0.51957)
    assert state.ne[0] == pytest.approx(16.580762e19, rel=1e-6)  # m^-3
    assert state.Te[0] == pytest.approx(2.6744, rel=1e-4)  # keV
    assert state.Ti[0] == pytest.approx(2.6744, rel=1e-4)


@pytest.mark.parametrize("case", ["case_04", "case_06"])
def test_geqdsk_state_is_valid(gpec_readers, case):
    path = INPUTS / "tokamaker" / case / "equilibrium.geqdsk"
    state = gpec_readers.geqdsk_state(path)
    assert isinstance(state, StabilityPlasmaState)
    assert state.psi.shape == (len(state.Z), len(state.R))
    with open(path) as f:
        gfile = geqdsk.read(f)
    _assert_psi_axis_is_at(state, gfile.rmagx, gfile.zmagx)
    assert (state.psi_boundary, state.Ip) == (gfile.sibdry, gfile.cpasma)
    for name, expected in (("F", gfile.fpol), ("q", gfile.qpsi), ("pressure", gfile.pres)):
        np.testing.assert_array_equal(getattr(state, name), expected, err_msg=name)


def test_history_profiles_are_on_a_uniform_psi_N_grid():
    with h5py.File(HISTORY, "r") as f:
        psi_N = f["history/state/eqdsk_data_psix_out"][:]
    for row in psi_N:
        np.testing.assert_allclose(row, np.linspace(0.0, 1.0, len(row)), rtol=0, atol=1e-12)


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
