"""_gpec_inputs (fast) and the Julia bridge on the DIII-D history (slow)."""
from pathlib import Path

import numpy as np
import pytest

from plasma_limits.mhd_stability.GPEC_interface import (GPECConfig, StabilityPlasmaState, _gpec_inputs,
                                                         _kinetic_inputs)

HISTORY = Path(__file__).parents[1] / "examples" / "DIIID" / "inputs" / "nsfsim" / "simulation_history.h5"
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
def test_bridge_on_history_step_7(gpec_model, gpec_readers):
    diagnostics, error, warnings = _evaluate(gpec_model, _gpec_inputs(gpec_readers.history_state(HISTORY, 7)),
                                             GPECConfig())
    assert error is None, error
    assert diagnostics.delta_W == pytest.approx(1.772414, rel=1e-5)
    assert diagnostics.beta_N == pytest.approx(2.5606182, rel=1e-7)
    assert diagnostics.internal_crossings == 0
    assert all(np.isfinite(float(getattr(diagnostics, name))) for name in (
        "delta_W_imag", "q0", "imag_energy_fraction", "plasma_asymmetry", "vacuum_asymmetry",
        "psi_N_start", "psi_N_end"))
    assert list(warnings) == [] or all(isinstance(w, str) for w in warnings)


@pytest.mark.slow
def test_bridge_returns_julia_error_as_text(gpec_model, gpec_readers):
    inputs = _gpec_inputs(gpec_readers.history_state(HISTORY, 7))
    inputs["q"] = inputs["q"][:-1]
    diagnostics, error, warnings = _evaluate(gpec_model, inputs, GPECConfig())
    assert diagnostics is None
    assert isinstance(error, str) and error


@pytest.mark.slow
@pytest.mark.parametrize("keyword, error_type", [({"no_such_keyword": 1.0}, "MethodError"),
                                                 ({"mu_i": "x"}, "TypeError")])
def test_bridge_returns_slayer_code_error_as_error(gpec_model, gpec_readers, keyword, error_type):
    state = gpec_readers.history_state(HISTORY, 7)
    slayer_kw = {**GPECConfig()._slayer_keywords(), **keyword}
    diagnostics, error, warnings = _evaluate(gpec_model, _gpec_inputs(state), GPECConfig(), _kinetic_inputs(state),
                                             slayer_kw)
    assert diagnostics is None
    assert error.startswith(error_type)
    assert not any(w.startswith("Delta_crit not computed") for w in warnings)


X = np.linspace(0.0, 1.0, 101)


@pytest.mark.slow
@pytest.mark.parametrize("factor, difference", [
    (np.ones(101), None), (-np.ones(101), None), (np.full(101, 1.009), None), (np.full(101, 0.991), None),
    (np.where((X < 0.045) | (X > 0.905), 1.5, 1.0), None),
    (np.where(np.isclose(X, 0.06), 1.053, 1.02), "+5.3 % (at psi_N 0.06)"),
    (-np.where(np.isclose(X, 0.89), 0.947, 0.98), "-5.3 % (at psi_N 0.89)")],
                         ids=["equal", "negative", "high_in_tolerance", "low_in_tolerance", "outside_range",
                              "too_high", "too_low_negative"])
def test_bridge_check_q(gpec_model, factor, difference):
    check_q = gpec_model.bridge.seval("""
        function (q)
            logger = RunLog()
            with_logger(() -> check_q((profiles=(q_spline=x -> 1 + 3x^2,),), q), logger)
            return logger.messages
        end""")
    expected = [] if difference is None else [
        f"q differs from GPEC's q by up to {difference}: q does not match psi and F"]
    assert list(check_q(factor * (1 + 3 * X ** 2))) == expected


@pytest.mark.slow
@pytest.mark.parametrize("size, delta_prime, warning_count", [(2, [10.0, 20.0], 0), (1, [None, None], 1),
                                                              (None, [None, None], 0)],
                         ids=["matching_matrix", "small_matrix", "no_matrix"])
def test_bridge_delta_prime_matrix_size(gpec_model, size, delta_prime, warning_count):
    # Two surfaces of an equilibrium with q = 2 and constant F: r_s = sqrt(psi_N) and K = 2 psi_N (psi_N >> 1e-4).
    rational_surfaces = gpec_model.bridge.seval("""
        function (size)
            surface(m, psifac) = (m=[m], n=[1], psifac=psifac, q=2.0, restype=(E=0.0, F=0.0, H=0.0))
            profiles = (xs=range(1e-4, 1.0, 400), q_spline=x -> 2.0, F_spline=x -> 2pi)
            matrix = size === nothing ? nothing : (matrix=[10.0i * (i == j) + 0.0im for i in 1:size, j in 1:size],)
            result = (equil=(params=(b0=1.0,), ro=1.0, psio=0.25, profiles=profiles),
                      surfaces=[surface(2, 0.5), surface(3, 0.8)], delta_prime=matrix)
            logger = RunLog()
            surfaces = with_logger(() -> rational_surfaces(result, [nothing, nothing]), logger)
            return surfaces, logger.messages
        end""")
    surfaces, warnings = rational_surfaces(size)
    assert [s.delta_prime for s in surfaces] == delta_prime
    assert [s.r_s for s in surfaces] == pytest.approx([0.5 ** 0.5, 0.8 ** 0.5], rel=1e-3)
    factors = [None if s.delta_prime is None else s.delta_prime_rs / s.delta_prime for s in surfaces]
    assert factors == ([None, None] if delta_prime[0] is None else pytest.approx([1.0, 1.6], rel=1e-3))
    assert len(warnings) == warning_count
    assert all(w == "Delta_prime not computed: GPEC gives a Delta' matrix for 1 of 2 rational surfaces"
               for w in warnings)
