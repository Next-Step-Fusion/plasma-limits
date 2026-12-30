"""Producer-independent equilibrium arrays used by GPEC."""

from dataclasses import dataclass, fields

import numpy as np


@dataclass(frozen=True)
class EquilibriumState:
    """An axisymmetric equilibrium, independent of its generating solver.

    R and Z are increasing grids in metres; psi has shape (nR, nZ) in Wb/rad.
    F (T m), pressure (Pa), and q share psi_n, normalized poloidal flux from
    axis (0) to separatrix (1). Ip is signed amperes. Arrays are copied and
    read-only. No interpolation or equilibrium solve is performed here.
    """

    R: np.ndarray
    Z: np.ndarray
    psi: np.ndarray
    psi_axis: float
    psi_boundary: float
    psi_n: np.ndarray
    F: np.ndarray
    pressure: np.ndarray
    q: np.ndarray
    Ip: float

    def __post_init__(self):
        for name in ("R", "Z", "psi", "psi_n", "F", "pressure", "q"):
            value = np.array(getattr(self, name), dtype=float, copy=True)
            if not np.isfinite(value).all():
                raise ValueError(f"{name} contains nonfinite values")
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        for name in ("R", "Z", "psi_n"):
            value = getattr(self, name)
            if value.ndim != 1 or len(value) < 4 or np.any(np.diff(value) <= 0):
                raise ValueError(
                    f"{name} must be a strictly increasing grid of >=4 points"
                )
        if self.R[0] <= 0 or self.psi.shape != (len(self.R), len(self.Z)):
            raise ValueError("Require positive R and psi with shape (nR, nZ)")
        if (
            self.psi_n[0] < 0
            or self.psi_n[-1] > 1
            or not np.isclose(self.psi_n[0], 0, rtol=0, atol=1e-12)
            or not np.isclose(self.psi_n[-1], 1, rtol=0, atol=1e-12)
        ):
            raise ValueError("Profiles must span normalized poloidal flux [0, 1]")
        for name in ("F", "pressure", "q"):
            if getattr(self, name).shape != self.psi_n.shape:
                raise ValueError(f"{name} must share the psi_n grid")
        if np.any(self.F == 0) or np.any(np.sign(self.F) != np.sign(self.F[-1])):
            raise ValueError("F must have a nonzero, consistent sign")
        for name in ("psi_axis", "psi_boundary", "Ip"):
            value = float(getattr(self, name))
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite")
            object.__setattr__(self, name, value)
        if self.Ip == 0 or abs(self.psi_boundary - self.psi_axis) < 1e-10:
            raise ValueError(
                "Nonzero plasma current and poloidal flux span are required"
            )

    def as_payload(self):
        return {
            field.name: value.tolist() if isinstance(value, np.ndarray) else value
            for field in fields(self)
            for value in [getattr(self, field.name)]
        }
