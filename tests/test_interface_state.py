"""PedestalPlasmaState: construction and array ownership."""
import copy
import dataclasses
import pickle

import numpy as np
import pytest

from plasma_limits.pedestal_prediction.ESCAPE_interface import PedestalPlasmaState

REQUIRED = {"R", "Z", "psi", "psi_axis", "psi_boundary", "R_axis", "Z_axis", "Ip",
            "F", "q", "boundary", "psi_N_Te", "Te", "psi_N_ne", "ne", "Z_eff", "P_tot_e"}
DEFAULTS = {"pressure": None, "species": "D", "Z_i": 1, "T_rat": 1.0, "pol_norm": False,
            "psi_N_inner_boundary": 0.85, "ne_sep": None, "dne_dpsi_N_inner": None, "dne_dpsi_N_sep": None}


def _array_fields(state):
    return {f.name: getattr(state, f.name) for f in dataclasses.fields(state)
            if isinstance(getattr(state, f.name), np.ndarray)}


def test_fields_and_defaults():
    fields = {f.name: f for f in dataclasses.fields(PedestalPlasmaState)}
    assert set(fields) == REQUIRED | set(DEFAULTS)
    for name in REQUIRED:
        assert fields[name].default is dataclasses.MISSING, name
    for name, default in DEFAULTS.items():
        assert fields[name].default == default, name


def test_constructs_with_defaults(synthetic_inputs):
    state = PedestalPlasmaState(**synthetic_inputs)
    for name, default in DEFAULTS.items():
        assert getattr(state, name) == default, name
    for name, value in synthetic_inputs.items():
        np.testing.assert_array_equal(getattr(state, name), value)


def test_positional_arguments_rejected(synthetic_inputs):
    with pytest.raises(TypeError):
        PedestalPlasmaState(*synthetic_inputs.values())


def test_frozen(synthetic_inputs):
    state = PedestalPlasmaState(**synthetic_inputs)
    with pytest.raises(dataclasses.FrozenInstanceError):
        state.Ip = 2e6


def test_arrays_are_float64_and_read_only(synthetic_inputs):
    inputs = dict(synthetic_inputs, pressure=[0, 1, 2, 3, 4, 5])
    state = PedestalPlasmaState(**inputs)
    arrays = _array_fields(state)
    assert set(arrays) == {"R", "Z", "psi", "F", "q", "pressure", "boundary",
                           "psi_N_Te", "Te", "psi_N_ne", "ne"}
    for name, arr in arrays.items():
        assert arr.dtype == np.float64, name
        assert not arr.flags.writeable, name
        with pytest.raises(ValueError):
            arr[...] = 0.0


def test_caller_arrays_are_copied(synthetic_inputs):
    state = PedestalPlasmaState(**synthetic_inputs)
    expected = {name: arr.copy() for name, arr in _array_fields(state).items()}
    for name, value in synthetic_inputs.items():
        if isinstance(value, np.ndarray):
            assert not np.shares_memory(getattr(state, name), value), name
            value[...] = -1.0
    for name, arr in expected.items():
        np.testing.assert_array_equal(getattr(state, name), arr)


@pytest.mark.parametrize("copier", [lambda obj: pickle.loads(pickle.dumps(obj)), copy.deepcopy],
                         ids=["pickle", "deepcopy"])
def test_copies_are_validated_and_read_only(synthetic_inputs, copier):
    state = PedestalPlasmaState(**synthetic_inputs, ne_sep=1e19)
    copied = copier(state)
    assert type(copied) is PedestalPlasmaState
    for f in dataclasses.fields(state):
        np.testing.assert_array_equal(getattr(copied, f.name), getattr(state, f.name), err_msg=f.name)
    for name, arr in _array_fields(copied).items():
        assert not arr.flags.writeable, name
        assert not np.shares_memory(arr, getattr(state, name)), name


def test_unpickling_runs_the_checks(synthetic_inputs, monkeypatch):
    data = pickle.dumps(PedestalPlasmaState(**synthetic_inputs))

    def refuse(self):
        raise ValueError("checked")

    monkeypatch.setattr(PedestalPlasmaState, "_validate", refuse)
    with pytest.raises(ValueError, match="checked"):
        pickle.loads(data)


def _set(**changes):
    return lambda inputs: changes


INVALID = {
    "R_2d": (lambda d: {"R": d["R"].reshape(1, -1)}, "R must be a 1D array"),
    "R_one_point": (_set(R=[2.0]), "R must be a 1D array with at least 2 points"),
    "R_decreasing": (lambda d: {"R": d["R"][::-1]}, "R must increase strictly"),
    "R_not_uniform": (_set(R=[1.0, 1.4, 2.0, 2.5, 3.0]), "R must be uniform"),
    "Z_not_uniform": (_set(Z=[-1.0, -0.6, 0.0, 0.5, 1.0]), "Z must be uniform"),
    "nr_not_nz": (lambda d: {"R": np.linspace(1.0, 3.0, 6), "psi": np.zeros((5, 6))}, "nr == nz"),
    "psi_shape": (lambda d: {"psi": d["psi"][:4]}, r"psi must have shape"),
    "F_2d": (lambda d: {"F": d["F"].reshape(2, 3)}, "F must be a 1D array"),
    "q_length": (_set(q=np.ones(5)), "q must have the shape of F"),
    "pressure_length": (_set(pressure=np.zeros(5)), "pressure must have the shape of F"),
    "boundary_columns": (lambda d: {"boundary": d["boundary"][:, :1]}, r"boundary must have shape \(N, 2\)"),
    "boundary_transposed": (lambda d: {"boundary": d["boundary"].T}, r"boundary must have shape \(N, 2\)"),
    "boundary_short": (lambda d: {"boundary": d["boundary"][:2]}, "N >= 3"),
    "profile_2d": (lambda d: {"Te": d["Te"].reshape(2, 3)}, "psi_N_Te and Te must be 1D"),
    "profile_length": (lambda d: {"Te": d["Te"][:5]}, r"len\(psi_N_Te\) = 6 != len\(Te\) = 5"),
    "Te_one_point": (_set(psi_N_Te=[1.0], Te=[0.1]), "psi_N_Te must have at least 2 points"),
    "ne_two_points": (_set(psi_N_ne=[0.8, 1.0], ne=[1e20, 3e19]), "psi_N_ne must have at least 3 points"),
    "psi_N_not_increasing": (_set(psi_N_ne=[0.0, 0.2, 0.2, 0.6, 0.8, 1.0]), "psi_N_ne must increase strictly"),
    "psi_N_not_at_1": (lambda d: {"psi_N_Te": 0.9 * d["psi_N_Te"]}, "psi_N_Te must end at the separatrix"),
    "species": (_set(species="T"), "species must be one of"),
    "inner_boundary_0": (_set(psi_N_inner_boundary=0.0), r"psi_N_inner_boundary must be in \(0, 1\)"),
    "inner_boundary_1": (_set(psi_N_inner_boundary=1.0), r"psi_N_inner_boundary must be in \(0, 1\)"),
    "inner_boundary_outside_ne": (_set(psi_N_ne=np.linspace(0.9, 1.0, 6)), "must be inside the ne profile"),
    "two_gradients": (_set(dne_dpsi_N_inner=-1e20, dne_dpsi_N_sep=-1e21), "not both"),
}


@pytest.mark.parametrize("change, match", INVALID.values(), ids=INVALID.keys())
def test_invalid_input_raises(synthetic_inputs, change, match):
    with pytest.raises(ValueError, match=match):
        PedestalPlasmaState(**{**synthetic_inputs, **change(synthetic_inputs)})


def test_valid_input_passes(synthetic_inputs):
    d = synthetic_inputs
    PedestalPlasmaState(**d)
    PedestalPlasmaState(**{**d, "pressure": np.zeros(6), "species": "D-T"})
    PedestalPlasmaState(**{**d, "psi_N_Te": [0.8, 1.0], "Te": [1.0, 0.1]})
    PedestalPlasmaState(**{**d, "psi_N_Te": np.append(d["psi_N_Te"][:-1], 1.0 - 1e-13),
                           "R": d["R"] * (1.0 + 1e-12 * np.arange(5))})


def test_float32_grid_passes(synthetic_inputs):
    grid = np.linspace(0.8, 2.1, 65).astype(np.float32)
    state = PedestalPlasmaState(**{**synthetic_inputs, "R": grid, "Z": grid - 1.45, "psi": np.zeros((65, 65))})
    np.testing.assert_array_equal(state.R, grid)


EQUIL_PARAMS_KEYS = {"nr", "nz", "rleft", "rdim", "zmid", "zdim", "psirz", "raxis", "zaxis",
                  "psimag", "psibry", "fpol", "qpsi", "pres", "ip", "rzout"}
GRID_SCALARS = ("rleft", "rdim", "zmid", "zdim")


def test_equil_params_reproduce_gfile(arc_state, ref_eq):
    eq = arc_state._to_equil_params()
    assert set(eq) == EQUIL_PARAMS_KEYS
    for key, value in eq.items():
        ref = ref_eq[key]
        if isinstance(value, np.ndarray):
            assert value.dtype == ref.dtype, key
            np.testing.assert_array_equal(value, ref, err_msg=key)
        elif key in GRID_SCALARS:
            assert abs(value - ref) <= np.spacing(ref), key
        else:
            assert value == ref and type(value) is type(ref), key


def test_equil_params_arrays_are_fresh(arc_state):
    eq, eq_again = arc_state._to_equil_params(), arc_state._to_equil_params()
    state_arrays = _array_fields(arc_state).values()
    for key, value in eq.items():
        if isinstance(value, np.ndarray):
            assert value.flags.writeable, key
            assert not np.shares_memory(value, eq_again[key]), key
            assert not any(np.shares_memory(value, arr) for arr in state_arrays), key


def test_equil_params_pressure(synthetic_inputs):
    eq = PedestalPlasmaState(**synthetic_inputs)._to_equil_params()
    np.testing.assert_array_equal(eq["pres"], np.zeros(6))
    assert eq["pres"].flags.writeable
    pressure = np.linspace(1e5, 1e3, 6)
    eq = PedestalPlasmaState(**synthetic_inputs, pressure=pressure)._to_equil_params()
    np.testing.assert_array_equal(eq["pres"], pressure)


KPROF_FIELDS = {"T_e": "Te", "psin_Te": "psi_N_Te", "n_e": "ne", "psin_ne": "psi_N_ne"}


def test_kprof_params_keys_and_values(synthetic_inputs):
    state = PedestalPlasmaState(**synthetic_inputs)
    kprof = state._to_kprof_params()
    assert set(kprof) == set(KPROF_FIELDS)
    for key, value in kprof.items():
        np.testing.assert_array_equal(value, getattr(state, KPROF_FIELDS[key]), err_msg=key)


def test_kprof_params_arrays_are_fresh(arc_state):
    kprof, kprof_again = arc_state._to_kprof_params(), arc_state._to_kprof_params()
    state_arrays = _array_fields(arc_state).values()
    for key, value in kprof.items():
        assert value.flags.writeable, key
        assert not np.shares_memory(value, kprof_again[key]), key
        assert not any(np.shares_memory(value, arr) for arr in state_arrays), key


def test_kprof_params_reproduce_reference(arc_state, ref_profiles):
    kprof = arc_state._to_kprof_params()
    assert set(kprof) == set(ref_profiles)
    for key, value in kprof.items():
        np.testing.assert_array_equal(value, ref_profiles[key], err_msg=key)


GEOMETRY_EXACT = ("Rmajor", "a", "kappa", "delta", "psi_N_pres", "V_plasma", "S_plasma", "r_psi")
GEOMETRY_CLOSE = ("gradr_fsa", "gradr2_fsa")


def test_solve_keywords_mapping(synthetic_inputs):
    """Each keyword and its value, with values that differ from the defaults. The flags are fixed."""
    state = PedestalPlasmaState(**synthetic_inputs, species="D-T", Z_i=2, T_rat=1.3, ne_sep=4e19,
                                pol_norm=True)
    keywords = state._solve_keywords()
    arrays = {key: keywords.pop(key) for key in ("equil_params", "kprof_params")}
    assert keywords == {"Z_i": 2, "Z_eff": 1.5, "P_tot_e": 1e7, "quasineutral_flag": True,
                        "T_rat_flag": True, "T_rat": 1.3, "pol_norm": True, "species": "D-T",
                        "regime_flag": "PT H-mode"}
    assert arrays["equil_params"].keys() == state._to_equil_params().keys()
    assert arrays["kprof_params"].keys() == state._to_kprof_params().keys()


def test_escape_geometry_from_arc_state(arc_state, ref_arc):
    """ESCAPE built from arc_state gives the geometry of the reference run (g-file mapping end to end)."""
    from escape.ESCAPE.ESCAPE_api import ESCAPE

    escape_state = ESCAPE(**arc_state._solve_keywords(), verbose=False)
    ref = ref_arc["state"]
    np.testing.assert_array_equal(escape_state.rgrid, arc_state.R)
    np.testing.assert_array_equal(escape_state.zgrid, arc_state.Z)
    for name in GEOMETRY_EXACT:
        np.testing.assert_array_equal(getattr(escape_state, name), ref[name], err_msg=name)
    for name in GEOMETRY_CLOSE:
        np.testing.assert_allclose(getattr(escape_state, name), ref[name], rtol=1e-12, atol=0, err_msg=name)


def test_escape_takes_plasma_options(arc_state):
    """ESCAPE built from states with non-default plasma options stores them."""
    from escape.ESCAPE.ESCAPE_api import ESCAPE

    state = dataclasses.replace(arc_state, species="D-T", Z_i=2, T_rat=1.2)
    escape_state = ESCAPE(**state._solve_keywords(), verbose=False)
    np.testing.assert_array_equal(escape_state.T_i, arc_state.Te * 1.2)
    np.testing.assert_array_equal(escape_state.n_i, arc_state.ne)
    assert (escape_state.T_rat_flag, escape_state.quasineutral_flag) == (True, True)
    assert (escape_state.M_eff, escape_state.Z_i, escape_state.regime_flag) == (2.5, 2, "PT H-mode")


def test_sc_params_without_gradients(synthetic_inputs):
    state = PedestalPlasmaState(**synthetic_inputs)
    assert state._sc_params() == {"psi_N_inner_boundary": 0.85, "ne_grad_bc_loc": "inner"}
    state = PedestalPlasmaState(**synthetic_inputs, psi_N_inner_boundary=0.9, ne_sep=4e19)
    assert state._sc_params() == {"psi_N_inner_boundary": 0.9, "ne_grad_bc_loc": "inner", "ne_x0": 4e19}


@pytest.fixture(scope="module")
def arc_escape_state(arc_state):
    from escape.ESCAPE.ESCAPE_api import ESCAPE

    return ESCAPE(**arc_state._solve_keywords(), verbose=False)


def _profile_gradient(state, psi_N):
    """dne/dpsi_N of the ne profile at psi_N, as ESCAPE reads it (bc_ig_helpers._input_gradient_at)."""
    return np.interp(psi_N, state.psi_N_ne, np.gradient(state.ne, state.psi_N_ne, edge_order=2))


@pytest.mark.parametrize("field, psi_N, loc", [("dne_dpsi_N_inner", 0.85, "inner"),
                                               ("dne_dpsi_N_inner", 0.9, "inner"),
                                               ("dne_dpsi_N_sep", 1.0, "outer")])
def test_gradient_conversion_equals_escape(arc_state, arc_escape_state, field, psi_N, loc):
    """The profile gradient, given as dne/dpsi_N, becomes ESCAPE's own dne/dx of that profile, bit for bit."""
    from escape.saarelma_connor import bc_ig_helpers

    inner = psi_N if field == "dne_dpsi_N_inner" else 0.85
    state = dataclasses.replace(arc_state, psi_N_inner_boundary=inner, **{field: _profile_gradient(arc_state, psi_N)})
    params = state._sc_params()
    assert params["ne_grad_bc_loc"] == loc
    assert params["dne_dx_bc"] == bc_ig_helpers._input_gradient_at(arc_escape_state, psi_N)


def test_x_geometry_on_a_grid_from_other_end_points(arc_state):
    """ESCAPE rebuilds R and Z with linspace; the conversion uses the same grids."""
    from escape.ESCAPE.ESCAPE_api import ESCAPE
    from escape.saarelma_connor import bc_ig_helpers

    R = arc_state.R + 1e-12 * np.arange(len(arc_state.R))
    state = dataclasses.replace(arc_state, R=R, dne_dpsi_N_inner=_profile_gradient(arc_state, 0.85))
    escape_state = ESCAPE(**state._solve_keywords(), verbose=False)
    assert not np.array_equal(escape_state.rgrid, state.R)
    assert state._sc_params()["dne_dx_bc"] == bc_ig_helpers._input_gradient_at(escape_state, 0.85)
