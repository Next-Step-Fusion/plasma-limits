"""Helpers for the input and result classes of the interfaces (stdlib and numpy only)."""
import dataclasses

import numpy as np

_GRID_ATOL = 1e-6  # Fraction of the grid span. It is larger than float32 rounding.


def _check_uniform_grid(name, x, reason=""):
    """Raise ValueError if x is not a strictly increasing, uniform 1D grid.

    reason is added to the uniform-grid message, after a colon.
    """
    if x.ndim != 1 or len(x) < 2:
        raise ValueError(f"{name} must be a 1D array with at least 2 points, got shape {x.shape}")
    step = np.diff(x)
    if not np.all(step > 0):
        raise ValueError(f"{name} must increase strictly")
    if not np.allclose(x, np.linspace(x[0], x[-1], len(x)), rtol=0.0, atol=_GRID_ATOL * (x[-1] - x[0])):
        raise ValueError(f"{name} must be uniform" + (f": {reason}" if reason else ""))


def _rebuild(cls, kwargs):
    """cls(**kwargs), with the arrays in kwargs made read-only.

    pickle and copy.deepcopy use it, so a copy goes through the constructor and its checks.
    """
    for value in kwargs.values():
        if isinstance(value, np.ndarray):
            value.flags.writeable = False
    return cls(**kwargs)


def _field_values(obj):
    return {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)}


def _read_only_copy(value):
    arr = np.array(value)
    arr.flags.writeable = False
    return arr
