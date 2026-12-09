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
