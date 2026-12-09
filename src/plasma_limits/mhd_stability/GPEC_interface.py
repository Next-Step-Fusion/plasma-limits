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
from pathlib import Path

__all__ = []


def _gpec_root():
    """dependencies/GPEC of the clone that plasma-limits is installed from, or None if it isn't checked out."""
    root = Path(__file__).resolve().parents[3] / "dependencies" / "GPEC"  # <root>/src/plasma_limits/mhd_stability/
    return root if (root / "Project.toml").is_file() else None


GPEC_ROOT = _gpec_root()
