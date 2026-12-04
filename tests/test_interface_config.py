"""FreeParams, SCConfig, EPEDConfig and load_eped_model."""
import copy
import dataclasses
import pickle
from pathlib import Path

import numpy as np
import pytest

from plasma_limits.pedestal_prediction.ESCAPE_interface import (EPEDConfig, EPEDModel, FreeParams, SCConfig,
                                                              load_eped_model)

DATA_DIR = Path(__file__).parent / "data"


# sc_params keys that ESCAPE_solve fills in from its defaults (SC_PARAM_DEFAULTS); the config doesn't give them.
ESCAPE_DEFAULT_KEYS = {"nFC_threshold": None, "nCX_threshold": None}
# sc_params keys that ESCAPE_solve writes before iteration 0 (the fixed n_e boundary values).
ESCAPE_WRITTEN_KEYS = ("dne_method", "dne_dx_bc", "dne_dx_neginf")
# sc_params keys that PedestalPlasmaState gives, with the values of the ARC baselines.
STATE_KEYS = {"psi_N_inner_boundary": 0.85, "ne_grad_bc_loc": "inner"}
COPIERS = {"pickle": lambda obj: pickle.loads(pickle.dumps(obj)), "deepcopy": copy.deepcopy}


def _baseline_solve_kw(name):
    """SOLVE_KW of iteration 0 of an ARC integration baseline, without the keys that ESCAPE adds."""
    baseline = np.load(DATA_DIR / name, allow_pickle=True).item()
    solve_kw = dict(baseline["iterations"][0]["SOLVE_KW"])
    for key, default in ESCAPE_DEFAULT_KEYS.items():
        assert solve_kw.pop(key) is default, key
    for key in ESCAPE_WRITTEN_KEYS:
        solve_kw.pop(key, None)
    for key, value in STATE_KEYS.items():
        assert solve_kw.pop(key) == value, key
    return solve_kw


def _assert_same_values_and_types(actual, expected):
    assert actual == expected
    for key, value in expected.items():
        assert type(actual[key]) is type(value), key
        if isinstance(value, dict):
            _assert_same_values_and_types(actual[key], value)


@pytest.mark.parametrize("baseline, settings", [
    ("arc_1d_baseline.npy", {}),
    ("arc_3d_baseline.npy", {"model": "3D", "implementation": "firedrake"}),
])
def test_params_equal_arc_baseline(baseline, settings):
    params = SCConfig(**settings).to_params()
    _assert_same_values_and_types(params, _baseline_solve_kw(baseline))


def test_solve_keywords_are_not_params():
    config = SCConfig(tanh_center_psiN=0.95, psiN_pwg=0.9)
    assert config._solve_keywords() == {"tanh_center_psiN": 0.95, "psiN_pwg": 0.9}
    assert SCConfig()._solve_keywords() == {"tanh_center_psiN": None, "psiN_pwg": None}
    params = config.to_params()
    assert not {"tanh_center_psiN", "psiN_pwg", "solver_kwargs"} & set(params)


def test_solver_kwargs_are_merged():
    params = SCConfig(solver_kwargs={"ivp_rtol": 1e-9, "ivp_atol": 1e-12}).to_params()
    assert params["ivp_rtol"] == 1e-9
    assert params["ivp_atol"] == 1e-12
    assert set(params) == set(SCConfig().to_params()) | {"ivp_rtol", "ivp_atol"}


def test_each_call_returns_new_dicts():
    config = SCConfig(solver_kwargs={"ne_inner": [1.0]})
    first, second = config.to_params(), config.to_params()
    assert first is not second
    assert first["free_params"] is not second["free_params"]
    assert first["ne_inner"] is not second["ne_inner"]
    assert first["ne_inner"] is not config.solver_kwargs["ne_inner"]

    first["initial_guess"] = "state"
    first["free_params"]["C_KBM"] = 1.0
    first["ne_inner"].append(2.0)
    assert config.to_params() == second


def test_solver_kwargs_are_copied_and_read_only():
    caller_kwargs = {"ne_inner": [1.0]}
    config = SCConfig(solver_kwargs=caller_kwargs)
    caller_kwargs["ivp_rtol"] = 1e-9
    caller_kwargs["ne_inner"].append(2.0)
    assert dict(config.solver_kwargs) == {"ne_inner": [1.0]}
    with pytest.raises(TypeError):
        config.solver_kwargs["ivp_rtol"] = 1e-9


@pytest.mark.parametrize("copier", COPIERS.values(), ids=COPIERS.keys())
@pytest.mark.parametrize("solver_kwargs", [{}, {"ne_inner": [1.0]}], ids=["default", "solver_kwargs"])
def test_config_copies(copier, solver_kwargs):
    config = SCConfig(solver_kwargs=solver_kwargs)
    copied = copier(config)
    assert copied == config
    assert copied.to_params() == config.to_params()
    with pytest.raises(TypeError):
        copied.solver_kwargs["ivp_rtol"] = 1e-9
    if solver_kwargs:
        assert copied.solver_kwargs["ne_inner"] is not config.solver_kwargs["ne_inner"]


def test_config_asdict():
    config = SCConfig(solver_kwargs={"ne_inner": [1.0]})
    values = dataclasses.asdict(config)
    assert values["solver_kwargs"] == {"ne_inner": [1.0]}
    assert values["free_params"] == dataclasses.asdict(config.free_params)
    assert values["solver_kwargs"]["ne_inner"] is not config.solver_kwargs["ne_inner"]


@pytest.mark.parametrize("cls, name", [(FreeParams, "C_KBM"), (SCConfig, "model"), (EPEDConfig, "name")])
def test_frozen_and_keyword_only(cls, name):
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(cls(), name, None)
    with pytest.raises(TypeError):
        cls(0.5)


@pytest.mark.parametrize("settings, message", [
    ({"model": "3d"}, "model must be one of"),
    ({"model": "coupled"}, "model must be one of"),
    ({"implementation": "fem"}, "implementation must be one of"),
    ({"model": "3D", "nFC_ic": "state"}, "nFC_ic='state'"),
    ({"model": "3D", "nCX_ic": "state"}, "nCX_ic='state'"),
    ({"initial_guess": "state"}, "initial_guess must be one of"),
    ({"initial_guess": "tanh_linear"}, "build_ne_initial_guess"),
    ({"solver_kwargs": {"x_res": 80}}, r"\['x_res'\]"),
    ({"solver_kwargs": {"initial_guess": "tanh"}}, r"\['initial_guess'\]"),
    ({"solver_kwargs": {"free_params": {}}}, r"\['free_params'\]"),
    ({"solver_kwargs": {"tanh_center": -0.01, "x_pwg": -0.02}}, r"\['tanh_center', 'x_pwg'\]"),
    ({"solver_kwargs": {"ne_x0": 4e19}}, r"\['ne_x0'\].*ne_sep"),
    ({"solver_kwargs": {"psi_N_inner_boundary": 0.9, "ne_grad_bc_loc": "outer"}},
     r"\['ne_grad_bc_loc', 'psi_N_inner_boundary'\].*PedestalPlasmaState"),
    ({"solver_kwargs": {"dne_method": "user", "dne_dx_bc": -1e20}}, r"\['dne_dx_bc', 'dne_method'\]"),
    ({"solver_kwargs": {"dne_dx_neginf": -1e20, "psi_N_dne_dx_neginf": 0.9, "tau_par": 1e-3}},
     r"\['dne_dx_neginf', 'psi_N_dne_dx_neginf', 'tau_par'\]"),
])
def test_invalid_settings_rejected(settings, message):
    with pytest.raises(ValueError, match=message):
        SCConfig(**settings)


@pytest.mark.parametrize("settings", [
    {},
    {"model": "3D", "implementation": "firedrake"},
    {"model": "3D", "implementation": "scipy"},
    {"nFC_ic": "state", "nCX_ic": "state"},
    {"initial_guess": "tanh_linear", "psiN_pwg": 0.9, "tanh_center_psiN": 0.95},
    {"solver_kwargs": {"ivp_rtol": 1e-9, "ne_inner": [1.0]}},
])
def test_valid_settings_accepted(settings):
    SCConfig(**settings)


@pytest.mark.parametrize("settings", [
    {"model": "3D", "implementation": "firedrake"},
    {"model": "3D", "implementation": "scipy"},
    {"model": "1D", "implementation": "firedrake"},
])
def test_firedrake_needed(settings):
    config = SCConfig(**settings)
    error = ModuleNotFoundError("No module named 'firedrake'")
    with pytest.raises(ImportError, match="needs Firedrake") as info:
        config._check_firedrake(False, error)
    assert info.value.__cause__ is error
    config._check_firedrake(True, None)


def test_firedrake_not_needed_for_1d_scipy():
    SCConfig()._check_firedrake(False, ModuleNotFoundError("No module named 'firedrake'"))


def test_replace_for_scans():
    config = SCConfig()
    changed = dataclasses.replace(config, free_params=dataclasses.replace(config.free_params, C_KBM=0.5))
    assert changed.to_params()["free_params"]["C_KBM"] == 0.5
    assert config.free_params.C_KBM == 0.3


@pytest.mark.parametrize("name", ["EPED1", "EPED_SPARC"])
def test_eped_names_accepted(name):
    assert EPEDConfig(name=name).name == name


def test_eped_defaults():
    config = EPEDConfig()
    assert (config.name, config.pres_gfile) == ("EPED1", False)


@pytest.mark.parametrize("name, error, message", [
    ("EPED_SCOPING", NotImplementedError, "qstar and nsfrac"),
    ("eped1", ValueError, "must be one of"),
    ("nope", ValueError, "must be one of"),
])
def test_eped_names_rejected(name, error, message):
    with pytest.raises(error, match=message):
        EPEDConfig(name=name)


class FakeEPED1:
    """Stands in for the Julia EPED1 model: has xbounds and records its calls."""

    xbounds = [[0.0, 2.0], [1.0, 3.0], [2.0, 4.0], [-1.0, 1.0], [0.0, 10.0],
               [1.0, 2.0], [1.0, 3.0], [0.0, 20.0], [1.0, 7.0], [1.0, 4.0]]

    def __init__(self):
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))


class FakeTensorFlowModel:
    """Stands in for an epednn_mit model, which load_eped_model must not call."""

    def __call__(self, *args, **kwargs):
        raise AssertionError("only EPED1 is warmed up")


@pytest.fixture
def fake_loader(monkeypatch):
    """Replace ESCAPE's load_epednn_model; return the list of (name, model) it gave out."""
    loaded = []

    def fake_load(name):
        model = FakeEPED1() if name == "EPED1" else FakeTensorFlowModel()
        loaded.append((name, model))
        return model

    monkeypatch.setattr("escape.epednn.epednn_call.load_epednn_model", fake_load)
    return loaded


def test_load_returns_model_with_its_config(fake_loader):
    config = EPEDConfig(pres_gfile=True)
    eped = load_eped_model(config)
    assert isinstance(eped, EPEDModel)
    assert eped.config is config
    assert fake_loader == [("EPED1", eped.model)]
    with pytest.raises(dataclasses.FrozenInstanceError):
        eped.model = None


def test_load_default_is_eped1(fake_loader):
    assert load_eped_model().config == EPEDConfig()
    assert [name for name, _ in fake_loader] == ["EPED1"]


def test_eped1_warm_up_call(fake_loader):
    model = load_eped_model(EPEDConfig()).model
    centers = [1.0, 2.0, 3.0, 0.0, 5.0, 1.5, 2.0, 10.0, 4.0, 2.5]
    assert model.calls == [(tuple(centers), {"only_powerlaw": False, "warn_nn_train_bounds": True})]
    assert all(type(x) is float for x in model.calls[0][0])


def test_eped_sparc_not_warmed_up(fake_loader):
    eped = load_eped_model(EPEDConfig(name="EPED_SPARC"))
    assert isinstance(eped.model, FakeTensorFlowModel)


def test_each_call_loads_again(fake_loader):
    first, second = load_eped_model(), load_eped_model()
    assert first.model is not second.model
    assert len(fake_loader) == 2


def test_load_needs_config(fake_loader):
    with pytest.raises(TypeError, match="EPEDConfig"):
        load_eped_model("EPED1")
    assert fake_loader == []


@pytest.mark.slow
def test_real_eped1_compiled_at_load():
    """Real EPED1 through juliacall. The first run of a session starts Julia (seconds to minutes)."""
    import time

    model = load_eped_model(EPEDConfig()).model
    center = np.array(model.xbounds, dtype=np.float64).mean(axis=1)
    start = time.perf_counter()
    solution = model(*(float(x) for x in center), only_powerlaw=False, warn_nn_train_bounds=True)
    assert time.perf_counter() - start < 0.5, "the call compiled again: the warm-up signature differs"
    assert np.isfinite(float(solution.pressure.GH.H))
    assert np.isfinite(float(solution.width.GH.H))
