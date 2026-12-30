"""Read one existing NSFsim history snapshot without importing NSFsim."""

import numpy as np

from .equilibrium import EquilibriumState


def read_history(path, *, step=-1):
    """Read a positional time index from toolkit history/state.

    NSFsim stores psi(R,Z) in Wb; GPEC takes Wb/rad, with the same axes.
    The exported F, p and q profiles use eqdsk_data_psix_out (poloidal flux),
    not the kinetic profiles' rho_tor grid. psi_separatrix is used rather
    than psi_boundary, which can describe an interior surface. Signed Ip comes
    from the toolkit's EQDSK header array (index 10), matching its export
    convention; the raw plasma_current field can have the opposite sign.
    """
    import h5py

    names = (
        "x_psi",
        "y_psi",
        "psi",
        "psi_axis",
        "psi_separatrix",
        "eqdsk_data_psix_out",
        "eqdsk_data_fpol_out",
        "eqdsk_data_pres_out",
        "eqdsk_data_qpsi_out",
        "eqdsk_plasma_equilibrium_data",
    )
    if not isinstance(step, int):
        raise TypeError("step must be an integer time index")
    with h5py.File(path, "r") as handle:
        group = handle["history/state"]
        missing = set(names) - set(group)
        if missing:
            raise ValueError(
                f"History is missing equilibrium fields: {sorted(missing)}"
            )
        count = group["psi"].shape[0]
        if not -count <= step < count:
            raise IndexError(f"step={step} outside history with {count} states")
        if any(group[name].shape[0] != count for name in names):
            raise ValueError("History fields do not share a time dimension")
        s = {name: group[name][step] for name in names}
    return EquilibriumState(
        R=s["x_psi"],
        Z=s["y_psi"],
        psi=s["psi"] / (2 * np.pi),
        psi_axis=s["psi_axis"] / (2 * np.pi),
        psi_boundary=s["psi_separatrix"] / (2 * np.pi),
        psi_n=s["eqdsk_data_psix_out"],
        F=s["eqdsk_data_fpol_out"],
        pressure=s["eqdsk_data_pres_out"],
        q=s["eqdsk_data_qpsi_out"],
        Ip=s["eqdsk_plasma_equilibrium_data"][10],
    )


def read_geqdsk(path):
    """Read an existing gEQDSK into the same array contract as read_history."""
    from freeqdsk import geqdsk

    with open(path) as handle:
        data = geqdsk.read(handle)
    return EquilibriumState(
        R=np.linspace(data.rleft, data.rleft + data.rdim, data.nx),
        Z=np.linspace(data.zmid - data.zdim / 2, data.zmid + data.zdim / 2, data.ny),
        psi=data.psi,
        psi_axis=data.simagx,
        psi_boundary=data.sibdry,
        psi_n=np.linspace(0, 1, data.nx),
        F=data.fpol,
        pressure=data.pres,
        q=data.qpsi,
        Ip=data.cpasma,
    )
