"""Run GPEC on DIII-D g-files from TokaMaker with the in-memory interface (ideal MHD, n = 1).

geqdsk_state reads a g-file with freeqdsk into a StabilityPlasmaState. The
script runs case_04 and case_06 of the DIII-D scan in
DIIID/inputs/tokamaker/ without a wall: case_04 is stable and case_06 is
unstable. No file is written. GPEC_DIIID_beta_scan_example.py runs the full
scan and tells why a point is unstable.

Needs GPEC (git submodule dependencies/GPEC). Run from the repository root:
    uv run python examples/GPEC_DIIID_geqdsk_example.py
"""
from pathlib import Path

import numpy as np
from freeqdsk import geqdsk

from plasma_limits.mhd_stability.GPEC_interface import StabilityPlasmaState, load_gpec, run_gpec

DATA_DIR = Path(__file__).parent / "DIIID" / "inputs" / "tokamaker"


def geqdsk_state(path):
    """The StabilityPlasmaState of a g-file, with Ip as the file gives it.

    freeqdsk gives psi[i_R, i_Z] in Wb/rad; the profiles are on a uniform psi_N grid.
    """
    with open(path) as f:
        data = geqdsk.read(f)

    return StabilityPlasmaState(
        R=np.linspace(data.rleft, data.rleft + data.rdim, data.nx),
        Z=np.linspace(data.zmid - data.zdim / 2, data.zmid + data.zdim / 2, data.ny),
        psi=data.psi.T,  # (R, Z) -> (Z, R)
        psi_axis=data.simagx,
        psi_boundary=data.sibdry,
        Ip=data.cpasma,
        F=data.fpol,
        q=data.qpsi,
        pressure=data.pres,
    )


if __name__ == "__main__":
    model = load_gpec()
    for case in ("case_04", "case_06"):
        state = geqdsk_state(DATA_DIR / case / "equilibrium.geqdsk")
        result = run_gpec(state, model)
        print(f"{case}: {result.stability}, delta_W {result.delta_W:+.6f}, beta_N {result.beta_N:.6f}, "
              f"internal crossings {result.internal_crossings}")
