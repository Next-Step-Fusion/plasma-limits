"""StabilityPlasmaState: construction and array ownership."""
import copy
import dataclasses
import pickle

import numpy as np
import pytest

from plasma_limits.mhd_stability.GPEC_interface import StabilityPlasmaState

FIELDS = {"R", "Z", "psi", "psi_axis", "psi_boundary", "Ip", "F", "q", "pressure"}
ARRAYS = {"R", "Z", "psi", "F", "q", "pressure"}


@pytest.fixture
def inputs():
    """Keyword arguments of a small StabilityPlasmaState (5x4 grid, 6-point profiles).

    The values are consistent in shape only; they are not a physical equilibrium.
    """
    R = np.linspace(1.0, 3.0, 5)
    Z = np.linspace(-1.0, 1.0, 4)
    RR, ZZ = np.meshgrid(R, Z)
    return dict(R=R, Z=Z, psi=(RR - 2.0) ** 2 + ZZ ** 2, psi_axis=0.0, psi_boundary=1.0, Ip=1e6,
                F=np.full(6, 5.0), q=np.linspace(1.0, 4.0, 6), pressure=np.linspace(1e5, 0.0, 6))


def test_fields_have_no_defaults():
    fields = {f.name: f for f in dataclasses.fields(StabilityPlasmaState)}
    assert set(fields) == FIELDS
    for f in fields.values():
        assert f.default is dataclasses.MISSING, f.name


def test_positional_arguments_rejected(inputs):
    with pytest.raises(TypeError):
        StabilityPlasmaState(*inputs.values())


def test_frozen(inputs):
    state = StabilityPlasmaState(**inputs)
    with pytest.raises(dataclasses.FrozenInstanceError):
        state.Ip = 2e6


def test_arrays_are_float64_and_read_only(inputs):
    state = StabilityPlasmaState(**dict(inputs, pressure=[0, 1, 2, 3, 4, 5]))
    for name in ARRAYS:
        arr = getattr(state, name)
        assert arr.dtype == np.float64, name
        assert not arr.flags.writeable, name
        with pytest.raises(ValueError):
            arr[...] = 0.0


def test_scalars_are_float(inputs):
    state = StabilityPlasmaState(**dict(inputs, psi_axis=np.float32(0.5), Ip=-1000000))
    for name in ("psi_axis", "psi_boundary", "Ip"):
        assert type(getattr(state, name)) is float, name
    assert state.Ip == -1e6


def test_caller_arrays_are_copied(inputs):
    state = StabilityPlasmaState(**inputs)
    expected = {name: getattr(state, name).copy() for name in ARRAYS}
    for name in ARRAYS:
        assert not np.shares_memory(getattr(state, name), inputs[name]), name
        inputs[name][...] = -1.0
    for name, arr in expected.items():
        np.testing.assert_array_equal(getattr(state, name), arr)


@pytest.mark.parametrize("copier", [lambda obj: pickle.loads(pickle.dumps(obj)), copy.deepcopy],
                         ids=["pickle", "deepcopy"])
def test_copies_are_equal_and_read_only(inputs, copier):
    state = StabilityPlasmaState(**inputs)
    copied = copier(state)
    assert type(copied) is StabilityPlasmaState
    for name in FIELDS:
        np.testing.assert_array_equal(getattr(copied, name), getattr(state, name), err_msg=name)
    for name in ARRAYS:
        assert not getattr(copied, name).flags.writeable, name
        assert not np.shares_memory(getattr(copied, name), getattr(state, name)), name


def test_unpickling_runs_the_checks(inputs, monkeypatch):
    data = pickle.dumps(StabilityPlasmaState(**inputs))

    def refuse(self):
        raise ValueError("checked")

    monkeypatch.setattr(StabilityPlasmaState, "_validate", refuse)
    with pytest.raises(ValueError, match="checked"):
        pickle.loads(data)


def _set(**changes):
    return lambda inputs: changes


INVALID = {
    "psi_nan": (lambda d: {"psi": np.where(d["psi"] > 1.5, np.nan, d["psi"])}, "psi must be finite"),
    "q_inf": (_set(q=[1.0, 2.0, np.inf, 3.0, 4.0, 5.0]), "q must be finite"),
    "Ip_nan": (_set(Ip=np.nan), "Ip must be finite"),
    "R_2d": (lambda d: {"R": d["R"].reshape(1, -1)}, "R must be a 1D array"),
    "R_decreasing": (lambda d: {"R": d["R"][::-1]}, "R must increase strictly"),
    "R_not_uniform": (_set(R=[1.0, 1.4, 2.0, 2.5, 3.0]), "R must be uniform$"),
    "Z_not_uniform": (_set(Z=[-1.0, -0.5, 0.2, 1.0]), "Z must be uniform$"),
    "Z_three_points": (lambda d: {"Z": d["Z"][:3], "psi": d["psi"][:3]}, "Z must have at least 4 points"),
    "R_not_positive": (lambda d: {"R": d["R"] - 1.0}, "R must be positive"),
    "psi_transposed": (lambda d: {"psi": d["psi"].T}, r"psi must have shape \(len\(Z\), len\(R\)\) = \(4, 5\)"),
    "F_2d": (lambda d: {"F": d["F"].reshape(2, 3)}, "F must be a 1D array"),
    "F_three_points": (_set(F=np.full(3, 5.0), q=np.ones(3), pressure=np.zeros(3)), "at least 4 points"),
    "q_length": (_set(q=np.ones(5)), "q must have the shape of F"),
    "pressure_length": (_set(pressure=np.zeros(5)), "pressure must have the shape of F"),
    "F_zero": (_set(F=[5.0, 5.0, 0.0, 5.0, 5.0, 5.0]), "F must have one sign and no zero"),
    "F_sign_change": (_set(F=[-5.0, 5.0, 5.0, 5.0, 5.0, 5.0]), "F must have one sign and no zero"),
    "Ip_zero": (_set(Ip=0.0), "Ip must not be 0"),
    "psi_span": (_set(psi_axis=1.0, psi_boundary=1.0 + 1e-12), r"\|psi_boundary - psi_axis\| must be at least"),
}


@pytest.mark.parametrize("change, match", INVALID.values(), ids=INVALID.keys())
def test_invalid_input_raises(inputs, change, match):
    with pytest.raises(ValueError, match=match):
        StabilityPlasmaState(**{**inputs, **change(inputs)})


def test_valid_input_passes(inputs):
    StabilityPlasmaState(**inputs)
    StabilityPlasmaState(**{**inputs, "F": -inputs["F"], "Ip": -1e6, "psi_axis": 1.0, "psi_boundary": 0.0})
    StabilityPlasmaState(**{**inputs, "q": -inputs["q"], "pressure": -inputs["pressure"]})


def test_float32_grid_passes(inputs):
    grid = np.linspace(0.8, 2.1, 65).astype(np.float32)
    state = StabilityPlasmaState(**{**inputs, "R": grid, "Z": grid - 1.45, "psi": np.zeros((65, 65))})
    np.testing.assert_array_equal(state.R, grid)
