"""Read a DIII-D equilibrium from NSFsim into a StabilityPlasmaState for GPEC.

Two readers give the same state: history_state reads one time step of an
NSFsim history file, and geqdsk_state reads a g-file. The input data is in
tests/data/gpec/.
"""
import h5py
import numpy as np
from freeqdsk import geqdsk

from plasma_limits.mhd_stability.GPEC_interface import StabilityPlasmaState


def history_state(path, step=-1):
    """The StabilityPlasmaState of one time step of an NSFsim history file.

    NSFsim gives psi in Wb (not divided by 2*pi), with psi[i_R, i_Z].
    plasma_current has the physical sign. psi, the eqdsk_* profiles and the
    EQDSK header stay in the frame of the NSFsim library, where Ip > 0; GPEC
    does not use the sign of psi or q.
    """
    with h5py.File(path, "r") as f:
        s = {key: value[step] for key, value in f["history/state"].items()}

    two_pi = 2 * np.pi
    return StabilityPlasmaState(
        R=s["x_psi"],
        Z=s["y_psi"],
        psi=s["psi"].T / two_pi,  # (R, Z) -> (Z, R), Wb -> Wb/rad
        psi_axis=s["psi_axis"] / two_pi,
        psi_boundary=s["psi_separatrix"] / two_pi,  # psi_boundary in the file is the psi_N = 0.995 surface
        Ip=s["plasma_current"],
        F=s["eqdsk_data_fpol_out"],  # on a uniform psi_N grid (eqdsk_data_psix_out)
        q=s["eqdsk_data_qpsi_out"],
        pressure=s["eqdsk_data_pres_out"],
    )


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
