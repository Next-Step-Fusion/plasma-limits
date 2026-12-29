"""_gpec_inputs (fast) and the Julia bridge on the DIII-D history (slow)."""
from pathlib import Path

import numpy as np
import pytest

from plasma_limits.mhd_stability.GPEC_interface import (GPECConfig, StabilityPlasmaState, _gpec_inputs,
                                                         _kinetic_inputs)

HISTORY = Path(__file__).parent / "data" / "gpec" / "simulation_history.h5"
KEYS = {"R", "Z", "psi", "psi_axis", "psi_boundary", "ip", "psi_1d", "f", "pressure", "q"}


@pytest.fixture
def state():
    """A 5x4 grid and 6-point profiles. a + (b - a) != b for these psi values."""
    R = np.linspace(1.0, 3.0, 5)
    Z = np.linspace(-1.0, 1.0, 4)
    RR, ZZ = np.meshgrid(R, Z)
    return StabilityPlasmaState(R=R, Z=Z, psi=0.2 - (RR - 2.0) ** 2 - ZZ ** 2, psi_axis=0.214158435,
                                psi_boundary=-0.0519426556, Ip=-1e6, F=np.full(6, -5.0),
                                q=np.linspace(1.0, 4.0, 6), pressure=np.linspace(1e5, 0.0, 6))


def test_inputs(state):
    inputs = _gpec_inputs(state)
    assert set(inputs) == KEYS
    assert inputs["psi"].shape == (len(state.R), len(state.Z))
    np.testing.assert_array_equal(inputs["psi"], state.psi.T)
    assert state.psi_axis + 1.0 * (state.psi_boundary - state.psi_axis) != state.psi_boundary
    assert inputs["psi_1d"][0] == state.psi_axis
    assert inputs["psi_1d"][-1] == state.psi_boundary
    np.testing.assert_allclose(np.diff(inputs["psi_1d"]), (state.psi_boundary - state.psi_axis) / 5, rtol=1e-12)
    for key, name in (("R", "R"), ("Z", "Z"), ("f", "F"), ("pressure", "pressure"), ("q", "q")):
        np.testing.assert_array_equal(inputs[key], getattr(state, name))
    assert (inputs["psi_axis"], inputs["psi_boundary"], inputs["ip"]) == (state.psi_axis, state.psi_boundary, state.Ip)


def _evaluate(model, inputs, config, kinetics=None, slayer_kw=None):
    b = model.bridge
    return b.evaluate(b.namedtuple(**inputs), b.namedtuple(**config._equilibrium_keywords()),
                      b.namedtuple(**config._force_balance_keywords()), b.namedtuple(**config._integrator_keywords()),
                      config.algorithm, None, None if kinetics is None else b.namedtuple(**kinetics),
                      b.namedtuple(**(slayer_kw or config._slayer_keywords())))


@pytest.mark.slow
def test_bridge_on_history_step_0(gpec_model, gpec_readers):
    diagnostics, error, warnings = _evaluate(gpec_model, _gpec_inputs(gpec_readers.history_state(HISTORY, 0)),
                                             GPECConfig())
    assert error is None, error
    assert diagnostics.delta_W == pytest.approx(0.596212, rel=1e-5)  # TASK.md Step 1.1, IMAS dd path
    assert diagnostics.beta_N == pytest.approx(2.2407093, rel=1e-7)
    assert diagnostics.internal_crossings == 0
    assert all(np.isfinite(float(getattr(diagnostics, name))) for name in (
        "delta_W_imag", "q0", "imag_energy_fraction", "plasma_asymmetry", "vacuum_asymmetry",
        "psi_N_start", "psi_N_end"))
    assert list(warnings) == [] or all(isinstance(w, str) for w in warnings)


@pytest.mark.slow
def test_bridge_returns_julia_error_as_text(gpec_model, gpec_readers):
    inputs = _gpec_inputs(gpec_readers.history_state(HISTORY, 0))
    inputs["q"] = inputs["q"][:-1]
    diagnostics, error, warnings = _evaluate(gpec_model, inputs, GPECConfig())
    assert diagnostics is None
    assert isinstance(error, str) and error


@pytest.mark.slow
def test_bridge_returns_slayer_code_error_as_error(gpec_model, gpec_readers):
    state = gpec_readers.history_state(HISTORY, 0)
    slayer_kw = {**GPECConfig()._slayer_keywords(), "no_such_keyword": 1.0}
    diagnostics, error, warnings = _evaluate(gpec_model, _gpec_inputs(state), GPECConfig(), _kinetic_inputs(state),
                                             slayer_kw)
    assert diagnostics is None
    assert error.startswith("MethodError")
    assert not any(w.startswith("Delta_crit not computed") for w in warnings)
