"""In-memory interface to GPEC (GeneralizedPerturbedEquilibrium.jl) for ideal MHD stability.

GPEC is a Julia package. This module calls it in-process through juliacall:
the caller gives the equilibrium as arrays, and results are returned in
memory. No file is written.

GPEC is loaded lazily, on first use, so importing this module needs only the
standard library and numpy.

GPEC comes from the git submodule ``dependencies/GPEC``. ``GPEC_ROOT`` is that
checkout, or None if it is not there. plasma-limits must be an editable install
from a clone, because GPEC is found relative to this file.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from plasma_limits._common import _field_values, _rebuild

__all__ = ["StabilityPlasmaState"]


def _gpec_root():
    """dependencies/GPEC of the clone that plasma-limits is installed from, or None if it isn't checked out."""
    root = Path(__file__).resolve().parents[3] / "dependencies" / "GPEC"  # <root>/src/plasma_limits/mhd_stability/
    return root if (root / "Project.toml").is_file() else None


GPEC_ROOT = _gpec_root()

_ARRAY_FIELDS = ("R", "Z", "psi", "F", "q", "pressure")
_SCALAR_FIELDS = ("psi_axis", "psi_boundary", "Ip")


@dataclass(frozen=True, eq=False, kw_only=True)
class StabilityPlasmaState:
    """The equilibrium of one GPEC run. All fields are keyword-only.

    The user fills in every field directly. The user is responsible for
    correct data and units. The state keeps float64, read-only copies of all
    arrays, so a later change to the caller's arrays has no effect on it.
    The names and units are those of PedestalPlasmaState, so the same arrays
    fill both states.

    Equilibrium grid:
        R (nr,), Z (nz,): uniform 1D grids [m].
        psi (nz, nr): poloidal flux on the (Z, R) grid [Wb/rad]
            (flux divided by 2*pi).
    Equilibrium scalars:
        psi_axis, psi_boundary: psi at the magnetic axis and at the LCFS [Wb/rad].
        Ip: plasma current [A], sign kept.
    Flux functions, on a uniform psi_N grid from 0 to 1 with len(F) points:
        F: R*B_phi [T m].
        q: safety factor.
        pressure: plasma pressure [Pa].
    """

    R: np.ndarray
    Z: np.ndarray
    psi: np.ndarray

    psi_axis: float
    psi_boundary: float
    Ip: float

    F: np.ndarray
    q: np.ndarray
    pressure: np.ndarray

    def __post_init__(self):
        for name in _ARRAY_FIELDS:
            arr = np.array(getattr(self, name), dtype=np.float64)
            arr.flags.writeable = False
            object.__setattr__(self, name, arr)
        for name in _SCALAR_FIELDS:
            object.__setattr__(self, name, float(getattr(self, name)))

    def __reduce__(self):
        return _rebuild, (type(self), _field_values(self))
