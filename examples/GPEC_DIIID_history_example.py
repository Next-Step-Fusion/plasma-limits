"""Run GPEC on DIII-D equilibria from an NSFsim history file with the in-memory interface (ideal MHD, n = 1).

history_state reads one time step of the history file
tests/data/gpec/simulation_history.h5. The script runs time steps 0 and 1
(case_08 and case_09 of the DIII-D scan) without a wall, and step 1 with an
ideal conformal wall. No file is written. GPEC_DIIID_geqdsk_example.py reads
the same equilibria from g-files.

h5py must be imported before Julia starts (load_gpec, load_eped_model): after
that, h5py can't load its HDF5 library.

Needs GPEC (git submodule dependencies/GPEC). Run from the repository root:
    uv run python examples/GPEC_DIIID_history_example.py
"""
from pathlib import Path

import h5py
import numpy as np

from plasma_limits.mhd_stability.GPEC_interface import GPECConfig, StabilityPlasmaState, load_gpec, run_gpec

HISTORY_FILE = Path(__file__).parents[1] / "tests" / "data" / "gpec" / "simulation_history.h5"


def history_state(path, step=-1):
    """The StabilityPlasmaState of one time step of an NSFsim history file.

    NSFsim gives psi in Wb (not divided by 2*pi), with psi[i_R, i_Z].
    plasma_current has the physical sign. psi, the eqdsk_* profiles and the
    EQDSK header stay in the frame of the NSFsim library, where Ip > 0; GPEC
    does not use the sign of psi or q.
    """
    with h5py.File(path, "r") as f:
        s = {key: value[step] for key, value in f["history/state"].items()}

    return StabilityPlasmaState(
        R=s["x_psi"],
        Z=s["y_psi"],
        psi=s["psi"].T / (2 * np.pi),  # (R, Z) -> (Z, R), Wb -> Wb/rad
        psi_axis=s["psi_axis"] / (2 * np.pi),
        psi_boundary=s["psi_separatrix"] / (2 * np.pi),  # psi_boundary in the file is the psi_N = 0.995 surface
        Ip=s["plasma_current"],
        F=s["eqdsk_data_fpol_out"],  # on a uniform psi_N grid (eqdsk_data_psix_out)
        q=s["eqdsk_data_qpsi_out"],
        pressure=s["eqdsk_data_pres_out"],
    )


if __name__ == "__main__":
    model = load_gpec()
    runs = [(0, GPECConfig()), (1, GPECConfig()), (1, GPECConfig(wall="ideal_conformal"))]
    for step, config in runs:
        state = history_state(HISTORY_FILE, step)
        result = run_gpec(state, model, config)
        print(f"step {step}, wall {config.wall}: {result.stability}, delta_W {result.delta_W:+.6f}, "
              f"beta_N {result.beta_N:.6f}, q0 {result.q0:.6f}")
