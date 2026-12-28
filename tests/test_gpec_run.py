"""run_gpec with a stub bridge (fast) and with GPEC on the DIII-D history (slow)."""
import dataclasses
import pickle
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from plasma_limits.mhd_stability.GPEC_interface import (GPECConfig, GPECModel, GPECResult, GPECRunError,
                                                         StabilityPlasmaState, _gpec_inputs, run_gpec)

HISTORY = Path(__file__).parent / "data" / "gpec" / "simulation_history.h5"
CASE_13 = Path(__file__).parents[1] / "examples" / "DIIID" / "inputs" / "nsfsim" / "case_13" / "equilibrium.geqdsk"
PROVENANCE = {"gpec_revision": "v0-test", "julia_version": "1.11.9", "julia_threads": 1}
DIAGNOSTICS = dict(delta_W=0.5, delta_W_imag=1e-12, delta_W_plasma=-1.5, delta_W_vacuum=2.0, mode_m=6,
                   mode_m_share=0.52, beta_N=2.2, q0=1.03, internal_crossings=0, imag_energy_fraction=1e-14,
                   plasma_asymmetry=1e-12, vacuum_asymmetry=0.0, psi_N_start=1e-4, psi_N_end=0.98, radial_nodes=221,
                   poloidal_modes=35)


def answer(warnings=(), crossing_psi_N=(), crossing_q=(), **changes):
    """The (diagnostics, error, warnings) of a successful bridge call."""
    return SimpleNamespace(**{**DIAGNOSTICS, **changes}, crossing_psi_N=list(crossing_psi_N),
                           crossing_q=list(crossing_q)), None, list(warnings)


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
    (inputs, equilibrium_kw, force_balance_kw, integrator_kw, algorithm, standoff_fraction), = model.bridge.calls
    assert inputs.keys() == _gpec_inputs(state).keys()
    np.testing.assert_array_equal(inputs["psi"], state.psi.T)
    assert equilibrium_kw == config._equilibrium_keywords()
    assert force_balance_kw == config._force_balance_keywords()
    assert integrator_kw == config._integrator_keywords()
    assert (algorithm, standoff_fraction) == (config.algorithm, standoff)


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


def test_julia_error_raises_run_error_with_warnings(state):
    model = stub_model((None, "DimensionMismatch: vectors must have same lengths", ["w1"]))
    with pytest.raises(GPECRunError, match="DimensionMismatch") as info:
        run_gpec(state, model)
    assert info.value.warnings == ("w1",)


@pytest.mark.slow
@pytest.mark.parametrize("step, stability, delta_W", [(0, "stable", 0.5962116), (1, "unstable", -1.6235375)])
def test_history_cases(gpec_model, gpec_readers, step, stability, delta_W):
    config = GPECConfig()
    result = run_gpec(gpec_readers.history_state(HISTORY, step), gpec_model, config)
    assert result.stability == stability
    assert result.delta_W == pytest.approx(delta_W, rel=1e-6)  # TASK.md Step 1.14
    assert result.internal_crossings == 0 and result.crossings == ()
    assert result.mode_m == 6
    assert result.delta_W_plasma + result.delta_W_vacuum == pytest.approx(result.delta_W, rel=1e-10)
    assert result.provenance == gpec_model.provenance
    assert dataclasses.asdict(result.config) == dataclasses.asdict(config)
    assert pickle.loads(pickle.dumps(result)).to_dict() == result.to_dict()  # no Julia object is left


@pytest.mark.slow
def test_crossing_location(gpec_model, gpec_readers):
    state = gpec_readers.geqdsk_state(CASE_13)
    result = run_gpec(state, gpec_model)
    assert result.internal_crossings == len(result.crossings) == 1
    assert result.crossings[0][0] == 0.970  # TASK.md Step 1.19 analysis
    assert result.stability == "unstable" and result.delta_W > 0


@pytest.mark.slow
def test_first_run_after_load_is_compiled(gpec_model, gpec_readers):
    state = gpec_readers.history_state(HISTORY, 1)
    times = []
    for _ in range(2):
        start = time.perf_counter()
        run_gpec(state, gpec_model)
        times.append(time.perf_counter() - start)
    assert times[0] < 2 * times[1], times


@pytest.mark.slow
def test_earlier_runs_do_not_change_a_result(gpec_model, gpec_readers):
    state = gpec_readers.history_state(HISTORY, 1)
    before = run_gpec(state, gpec_model).to_dict()
    run_gpec(gpec_readers.geqdsk_state(HISTORY.with_name("case_14.geqdsk")), gpec_model)
    run_gpec(state, gpec_model, GPECConfig(wall="ideal_conformal"))
    assert run_gpec(state, gpec_model).to_dict() == before
