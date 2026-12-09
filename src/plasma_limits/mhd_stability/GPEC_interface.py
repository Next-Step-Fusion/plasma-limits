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

from plasma_limits._common import _check_uniform_grid, _field_values, _rebuild

__all__ = ["StabilityPlasmaState"]


def _gpec_root():
    """dependencies/GPEC of the clone that plasma-limits is installed from, or None if it isn't checked out."""
    root = Path(__file__).resolve().parents[3] / "dependencies" / "GPEC"  # <root>/src/plasma_limits/mhd_stability/
    return root if (root / "Project.toml").is_file() else None


GPEC_ROOT = _gpec_root()

_ARRAY_FIELDS = ("R", "Z", "psi", "F", "q", "pressure")
_SCALAR_FIELDS = ("psi_axis", "psi_boundary", "Ip")
_MIN_POINTS = 4  # GPEC fits cubic splines to the grids and the profiles.
_MIN_PSI_SPAN = 1e-10  # GPEC's IMAS reader stops on a smaller |psi_boundary - psi_axis|.


@dataclass(frozen=True, eq=False, kw_only=True)
class StabilityPlasmaState:
    """The equilibrium of one GPEC run. All fields are keyword-only.

    The user fills in every field directly. The user is responsible for
    correct data and units. The state keeps float64, read-only copies of all
    arrays, so a later change to the caller's arrays has no effect on it.
    The names and units are those of PedestalPlasmaState, so the same arrays
    fill both states. The constructor raises ValueError on shapes, grids and
    values that make GPEC crash or misread the input.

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
        self._validate()

    def __reduce__(self):
        return _rebuild, (type(self), _field_values(self))

    def _validate(self):
        """Raise ValueError on inputs that make GPEC crash or misread them without an error.

        Units and physical values are not checked.
        """
        for name in _ARRAY_FIELDS + _SCALAR_FIELDS:
            if not np.all(np.isfinite(getattr(self, name))):
                raise ValueError(f"{name} must be finite")
        for name in ("R", "Z"):
            _check_uniform_grid(name, getattr(self, name))
            if len(getattr(self, name)) < _MIN_POINTS:
                raise ValueError(f"{name} must have at least {_MIN_POINTS} points: GPEC fits cubic splines")
        if self.R[0] <= 0.0:
            raise ValueError(f"R must be positive, got R[0] = {self.R[0]!r}")
        if self.psi.shape != (len(self.Z), len(self.R)):
            raise ValueError(f"psi must have shape (len(Z), len(R)) = {(len(self.Z), len(self.R))}, "
                             f"got {self.psi.shape}")
        if self.F.ndim != 1 or len(self.F) < _MIN_POINTS:
            raise ValueError(f"F must be a 1D array with at least {_MIN_POINTS} points, got shape {self.F.shape}")
        for name in ("q", "pressure"):
            if getattr(self, name).shape != self.F.shape:
                raise ValueError(f"{name} must have the shape of F {self.F.shape}, got {getattr(self, name).shape}")
        if np.any(self.F == 0.0) or np.any(np.sign(self.F) != np.sign(self.F[-1])):
            raise ValueError("F must have one sign and no zero: GPEC uses |F| and the sign of F[-1]")
        if self.Ip == 0.0:
            raise ValueError("Ip must not be 0")
        span = abs(self.psi_boundary - self.psi_axis)
        if span < _MIN_PSI_SPAN:
            raise ValueError(f"|psi_boundary - psi_axis| must be at least {_MIN_PSI_SPAN} Wb/rad, got {span!r}")
