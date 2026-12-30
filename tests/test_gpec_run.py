"""run_gpec with a stub bridge (fast) and with GPEC on the DIII-D history (slow)."""
import dataclasses
import pickle
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from plasma_limits.mhd_stability.GPEC_interface import (GPECConfig, GPECModel, GPECResult, GPECRunError,
                                                         RationalSurface, StabilityPlasmaState, _gpec_inputs, run_gpec)

HISTORY = Path(__file__).parents[1] / "examples" / "DIIID" / "inputs" / "nsfsim" / "simulation_history.h5"
TOKAMAKER_CASE_04 = (Path(__file__).parents[1] / "examples" / "DIIID" / "inputs" / "tokamaker" / "case_04"
                     / "equilibrium.geqdsk")
PROVENANCE = {"gpec_revision": "v0-test", "julia_version": "1.11.9", "julia_threads": 1}
DIAGNOSTICS = dict(delta_W=0.5, delta_W_imag=1e-12, delta_W_plasma=-1.5, delta_W_vacuum=2.0, mode_m=6,
                   mode_m_share=0.52, beta_N=2.2, q0=1.03, internal_crossings=0, imag_energy_fraction=1e-14,
                   plasma_asymmetry=1e-12, vacuum_asymmetry=0.0, psi_N_start=1e-4, psi_N_end=0.98, radial_nodes=221,
                   poloidal_modes=35)


def surface(m, psi_N, delta_prime, delta_prime_rs=None, delta_crit=None, delta_eff=None, r_s=0.5):
    """One entry of diagnostics.rational_surfaces, with numpy types."""
    values = dict(delta_prime=delta_prime, delta_prime_rs=delta_prime_rs, delta_crit=delta_crit, delta_eff=delta_eff)
    return SimpleNamespace(m=np.int64(m), n=np.int64(1), psi_N=np.float64(psi_N), q=np.float64(m),
                           r_s=np.float64(r_s),
                           **{name: None if value is None else np.float64(value) for name, value in values.items()})


SURFACES = (surface(2, 0.625, 358.8, 315.4, 27.7, 287.7), surface(3, 0.82, None, None, 23.4, None, r_s=0.6))
KINETICS = dict(psi_N_kinetic=np.linspace(0.0, 1.0, 5), ne=np.linspace(1e20, 2e19, 5), Te=np.linspace(2.5, 0.1, 5),
                Ti=np.linspace(2.0, 0.1, 5), omega_E=np.zeros(5), Z_eff=np.full(5, 1.5))


def answer(warnings=(), crossing_psi_N=(), crossing_q=(), rational_surfaces=SURFACES, **changes):
    """The (diagnostics, error, warnings) of a successful bridge call."""
    return SimpleNamespace(**{**DIAGNOSTICS, **changes}, crossing_psi_N=list(crossing_psi_N),
                           crossing_q=list(crossing_q), rational_surfaces=list(rational_surfaces)), None, list(warnings)


class StubBridge:
    """The Python side of GPECBridge: records the call and returns a fixed answer."""

    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    def namedtuple(self, **kw):
        return kw

    def evaluate(self, *args):
        self.calls.append(args)
        return self.answer


def stub_model(answer):
    return GPECModel(gpec=None, bridge=StubBridge(answer), provenance=dict(PROVENANCE))


@pytest.fixture
def state():
    R = np.linspace(1.0, 3.0, 5)
    Z = np.linspace(-1.0, 1.0, 4)
    RR, ZZ = np.meshgrid(R, Z)
    return StabilityPlasmaState(R=R, Z=Z, psi=(RR - 2.0) ** 2 + ZZ ** 2, psi_axis=0.0, psi_boundary=1.0, Ip=1e6,
                                F=np.full(6, 5.0), q=np.linspace(1.0, 4.0, 6), pressure=np.linspace(1e5, 0.0, 6))


@pytest.mark.parametrize("argument, match", [("state", "StabilityPlasmaState"), ("model", "see load_gpec"),
                                             ("config", "GPECConfig")])
def test_wrong_type_raises_before_gpec(state, argument, match):
    model = stub_model(answer())
    arguments = {"state": state, "model": model, "config": GPECConfig(), argument: object()}
    with pytest.raises(TypeError, match=match):
        run_gpec(**arguments)
    assert model.bridge.calls == []


@pytest.mark.parametrize("config, standoff", [(GPECConfig(), None),
                                              (GPECConfig(wall="ideal_conformal", standoff_fraction=0.3), 0.3),
                                              (GPECConfig(algorithm="Forward"), None)])
def test_arguments_given_to_the_bridge(state, config, standoff):
    model = stub_model(answer())
    run_gpec(state, model, config)
    (inputs, equilibrium_kw, force_balance_kw, integrator_kw, algorithm, standoff_fraction, kinetics,
     slayer_kw), = model.bridge.calls
    assert inputs.keys() == _gpec_inputs(state).keys()
    np.testing.assert_array_equal(inputs["psi"], state.psi.T)
    assert equilibrium_kw == config._equilibrium_keywords()
    assert force_balance_kw == config._force_balance_keywords()
    assert integrator_kw == config._integrator_keywords()
    assert (algorithm, standoff_fraction) == (config.algorithm, standoff)
    assert kinetics is None
    assert slayer_kw == config._slayer_keywords()


def test_kinetic_profiles_given_to_the_bridge(state):
    model = stub_model(answer())
    run_gpec(dataclasses.replace(state, **KINETICS), model, GPECConfig(delta_crit_model="toroidal"))
    (*_, kinetics, slayer_kw), = model.bridge.calls
    assert kinetics.keys() == {"psi", "n_e", "T_e", "T_i", "omega_E", "zeff"}
    for key, name in (("psi", "psi_N_kinetic"), ("n_e", "ne"), ("omega_E", "omega_E"), ("zeff", "Z_eff")):
        np.testing.assert_array_equal(kinetics[key], KINETICS[name])
    np.testing.assert_allclose(kinetics["T_e"], KINETICS["Te"] * 1000, rtol=1e-15)  # eV
    np.testing.assert_allclose(kinetics["T_i"], KINETICS["Ti"] * 1000, rtol=1e-15)
    assert slayer_kw["dc_type"] == "toroidal"


def test_result(state):
    config = GPECConfig(n=2)
    model = stub_model(answer(["w1", "w2"], radial_nodes=np.int64(221), mode_m=np.int64(6)))
    result = run_gpec(state, model, config)
    assert isinstance(result, GPECResult)
    assert result.stability == "stable"
    for name, value in DIAGNOSTICS.items():
        assert getattr(result, name) == value
        assert type(getattr(result, name)) is type(value), name
    assert result.crossings == ()
    assert result.warnings == ("w1", "w2")
    assert result.provenance == PROVENANCE and result.provenance is not model.provenance
    assert result.config is config


def test_unstable_verdict(state):
    model = stub_model(answer(delta_W=-1.6))
    assert run_gpec(state, model).stability == "unstable"


def test_crossings(state):
    model = stub_model(answer(internal_crossings=2, crossing_psi_N=[0.838, np.float64(0.97)],
                              crossing_q=[np.float64(2.97), 4.71]))
    result = run_gpec(state, model)
    assert result.crossings == ((0.838, 2.97), (0.97, 4.71))
    assert all(type(value) is float for crossing in result.crossings for value in crossing)
    assert result.stability == "unstable"


def test_rational_surfaces(state):
    result = run_gpec(state, stub_model(answer()))
    assert result.rational_surfaces == (
        RationalSurface(m=2, n=1, psi_N=0.625, q=2.0, r_s=0.5, delta_prime=358.8, delta_prime_rs=315.4,
                        delta_crit=27.7, delta_eff=287.7),
        RationalSurface(m=3, n=1, psi_N=0.82, q=3.0, r_s=0.6, delta_prime=None, delta_prime_rs=None,
                        delta_crit=23.4, delta_eff=None))
    first, second = result.rational_surfaces
    assert [type(value) for value in dataclasses.astuple(first)] == [int, int] + [float] * 7
    assert type(second.delta_crit) is float
    assert (second.delta_prime, second.delta_prime_rs, second.delta_eff) == (None, None, None)


@pytest.mark.parametrize("surfaces", [(), (surface(2, 0.625, None), surface(3, 0.82, None))],
                         ids=["no_surface", "no_delta_prime_matrix"])
def test_rational_surfaces_without_delta_prime(state, surfaces):
    result = run_gpec(state, stub_model(answer(rational_surfaces=surfaces)))
    assert [s.m for s in result.rational_surfaces] == [s.m for s in surfaces]
    assert all(s.delta_prime is None and s.r_s == 0.5 for s in result.rational_surfaces)


def test_rational_surfaces_without_kinetic_profiles(state):
    result = run_gpec(state, stub_model(answer(rational_surfaces=[surface(2, 0.625, 358.8, 315.4)])))
    surface_2_1, = result.rational_surfaces
    assert (surface_2_1.delta_prime, surface_2_1.delta_prime_rs) == (358.8, 315.4)
    assert (surface_2_1.delta_crit, surface_2_1.delta_eff) == (None, None)


def test_julia_error_raises_run_error_with_warnings(state):
    model = stub_model((None, "DimensionMismatch: vectors must have same lengths", ["w1"]))
    with pytest.raises(GPECRunError, match="DimensionMismatch") as info:
        run_gpec(state, model)
    assert info.value.warnings == ("w1",)


@pytest.mark.slow
@pytest.mark.parametrize("step, stability, mode_m, delta_W, delta_prime_2_1", [
    (7, "stable", 5, 1.7724143, 56.302),
    (13, "unstable", 6, -1.2123379, -241.184)])
def test_history_cases(gpec_model, gpec_readers, step, stability, mode_m, delta_W, delta_prime_2_1):
    config = GPECConfig()
    result = run_gpec(gpec_readers.history_state(HISTORY, step), gpec_model, config)
    assert result.stability == stability
    assert result.delta_W == pytest.approx(delta_W, rel=1e-6)
    assert result.internal_crossings == 0 and result.crossings == ()
    assert result.warnings == ()
    assert result.mode_m == mode_m
    assert result.delta_W_plasma + result.delta_W_vacuum == pytest.approx(result.delta_W, rel=1e-10)
    assert result.provenance == gpec_model.provenance
    assert dataclasses.asdict(result.config) == dataclasses.asdict(config)
    assert pickle.loads(pickle.dumps(result)).to_dict() == result.to_dict()  # no Julia object is left
    assert [(s.m, s.n) for s in result.rational_surfaces] == [(2, 1), (3, 1), (4, 1), (5, 1)]
    first = result.rational_surfaces[0]
    assert first.delta_prime == pytest.approx(delta_prime_2_1, rel=1e-4)
    assert all(s.delta_crit is not None for s in result.rational_surfaces)
    r_s = [s.r_s for s in result.rational_surfaces]
    assert r_s == sorted(r_s) and r_s[0] > 0
    if step == 7:
        assert first.psi_N == pytest.approx(0.63062, abs=1e-4)
        assert first.q == pytest.approx(2.0, abs=1e-3)
        assert first.r_s == pytest.approx(0.49937, rel=1e-4)
        assert first.delta_prime_rs == pytest.approx(49.915, rel=1e-3)
        assert first.delta_crit == pytest.approx(57.759, rel=1e-3)
        assert first.delta_eff == pytest.approx(first.delta_prime_rs - first.delta_crit, rel=1e-12)


@pytest.mark.slow
def test_wrong_q_gives_only_a_warning(gpec_model, gpec_readers):
    state = gpec_readers.history_state(HISTORY, 7)
    given = run_gpec(state, gpec_model).to_dict()
    wrong = run_gpec(dataclasses.replace(state, q=1.05 * state.q), gpec_model).to_dict()
    assert given.pop("warnings") == ()
    warning, = wrong.pop("warnings")
    assert warning.startswith("q differs from GPEC's q by up to +4.8 % (at psi_N ")
    assert wrong == given


@pytest.mark.slow
def test_kinetic_profiles_change_no_ideal_result(gpec_model, gpec_readers):
    state = gpec_readers.history_state(HISTORY, 7)
    no_kinetics = dataclasses.replace(state, psi_N_kinetic=None, ne=None, Te=None, Ti=None, omega_E=None, Z_eff=None)
    with_kinetics, without = run_gpec(state, gpec_model), run_gpec(no_kinetics, gpec_model)
    assert without.delta_W == with_kinetics.delta_W
    assert without.delta_W == pytest.approx(1.7724143, rel=1e-6)
    assert [(s.r_s, s.delta_prime, s.delta_prime_rs) for s in without.rational_surfaces] == [
        (s.r_s, s.delta_prime, s.delta_prime_rs) for s in with_kinetics.rational_surfaces]
    assert without.rational_surfaces[0].delta_prime_rs == pytest.approx(49.915, rel=1e-3)
    assert all((s.delta_crit, s.delta_eff) == (None, None) for s in without.rational_surfaces)


@pytest.mark.slow
def test_toroidal_delta_crit(gpec_model, gpec_readers):
    result = run_gpec(gpec_readers.history_state(HISTORY, 7), gpec_model, GPECConfig(delta_crit_model="toroidal"))
    assert result.rational_surfaces[0].delta_crit == pytest.approx(52.609, rel=1e-3)


@pytest.mark.slow
def test_forward_gives_no_delta_prime(gpec_model, gpec_readers):
    result = run_gpec(gpec_readers.history_state(HISTORY, 7), gpec_model, GPECConfig(algorithm="Forward"))
    assert [(s.m, s.n) for s in result.rational_surfaces] == [(2, 1), (3, 1), (4, 1), (5, 1)]
    assert all((s.delta_prime, s.delta_prime_rs, s.delta_eff) == (None, None, None) for s in result.rational_surfaces)
    assert result.rational_surfaces[0].r_s == pytest.approx(0.49937, rel=1e-4)
    assert result.rational_surfaces[0].delta_crit == pytest.approx(57.759, rel=1e-3)


@pytest.mark.slow
def test_rejected_kinetic_profiles_keep_the_ideal_result(gpec_model, gpec_readers):
    state = gpec_readers.history_state(HISTORY, 7)
    x = state.psi_N_kinetic
    # Hollow ne with a peaked Ti: GPEC's layer checks fail at all surfaces.
    state = dataclasses.replace(state, ne=2e19 + 4e19 * x ** 2, Te=np.ones_like(x), Ti=2.0 - 1.9 * x)
    result = run_gpec(state, gpec_model)
    assert result.stability == "stable"
    assert result.delta_W == pytest.approx(1.7724143, rel=1e-6)
    assert result.rational_surfaces[0].delta_prime == pytest.approx(56.302, rel=1e-4)
    assert [s.delta_prime_rs for s in result.rational_surfaces] == pytest.approx(
        [49.915, 13.957, -11.095, -23.102], rel=1e-4)
    assert all((s.delta_crit, s.delta_eff) == (None, None) for s in result.rational_surfaces)
    assert len(result.warnings) == 4
    for warning, name in zip(result.warnings, ("2/1", "3/1", "4/1", "5/1")):
        assert warning.startswith(f"Delta_crit not computed at {name}: ArgumentError")


@pytest.mark.slow
def test_profiles_rejected_at_one_surface(gpec_model, gpec_readers):
    state = gpec_readers.history_state(HISTORY, 7)
    x = state.psi_N_kinetic
    # The pressure gradient is positive at 2/1 (psi_N 0.63) and negative at the other surfaces.
    ne, T = 1e19 + 1e20 * x * (1.5 - x), 2.0 - 0.2 * x
    result = run_gpec(dataclasses.replace(state, ne=ne, Te=T, Ti=T), gpec_model)
    assert result.delta_W == pytest.approx(1.7724143, rel=1e-6)
    first, *others = result.rational_surfaces
    assert (first.delta_crit, first.delta_eff) == (None, None)
    assert [s.delta_crit for s in others] == pytest.approx([36.343, 19.649, 8.020], rel=1e-3)
    assert all(s.delta_eff == s.delta_prime_rs - s.delta_crit for s in others)
    assert [s.delta_prime_rs for s in result.rational_surfaces] == pytest.approx(
        [49.915, 13.957, -11.095, -23.102], rel=1e-4)
    warning, = result.warnings
    assert warning.startswith("Delta_crit not computed at 2/1: ArgumentError")
    assert "P_perp" in warning


@pytest.mark.slow
def test_crossing_location(gpec_model, gpec_readers):
    state = gpec_readers.geqdsk_state(TOKAMAKER_CASE_04)
    # Only a test input: with the higher pressure, psi is not a solution of the Grad-Shafranov equation.
    state = dataclasses.replace(state, pressure=1.82 * state.pressure)
    result = run_gpec(state, gpec_model)
    assert result.internal_crossings == len(result.crossings) == 2
    psi_N, q = zip(*result.crossings)
    assert psi_N == pytest.approx((0.828, 0.988), abs=2e-3)
    assert q == pytest.approx((3.03, 5.11), rel=2e-2)
    assert result.stability == "unstable" and result.delta_W > 0


@pytest.mark.slow
def test_first_run_after_load_is_compiled(gpec_model, gpec_readers):
    state = gpec_readers.history_state(HISTORY, 13)
    times = []
    for _ in range(2):
        start = time.perf_counter()
        run_gpec(state, gpec_model)
        times.append(time.perf_counter() - start)
    assert times[0] < 2 * times[1], times


@pytest.mark.slow
def test_earlier_runs_do_not_change_a_result(gpec_model, gpec_readers):
    state = gpec_readers.history_state(HISTORY, 13)
    before = run_gpec(state, gpec_model).to_dict()
    run_gpec(gpec_readers.geqdsk_state(TOKAMAKER_CASE_04), gpec_model)
    run_gpec(state, gpec_model, GPECConfig(wall="ideal_conformal"))
    assert run_gpec(state, gpec_model).to_dict() == before
