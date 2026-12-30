"""Run GPEC on DIII-D equilibria from an NSFsim history file with the in-memory interface (n = 1).

history_state reads one time step of an NSFsim history file. The script runs
steps 7 and 13 of the DIII-D beta scan in DIIID/inputs/nsfsim/ without a wall,
and step 13 with an ideal conformal wall. Each result line also gives the
tearing values of the 2/1 surface (Delta' per r_s, Delta_crit, Delta_eff);
they have no meaning on an unstable line. No file is written.
GPEC_DIIID_geqdsk_example.py reads equilibria from g-files.

h5py must be imported before Julia starts (load_gpec, load_eped_model): after
that, h5py can't load its HDF5 library.

Needs GPEC (git submodule dependencies/GPEC). Run from the repository root:
    uv run python examples/GPEC_DIIID_history_example.py
"""
from pathlib import Path

import h5py
import numpy as np

from plasma_limits.mhd_stability.GPEC_interface import GPECConfig, StabilityPlasmaState, load_gpec, run_gpec

HISTORY_FILE = Path(__file__).parent / "DIIID" / "inputs" / "nsfsim" / "simulation_history.h5"


def history_state(path, step=-1):
    """The StabilityPlasmaState of one time step of an NSFsim history file.

    NSFsim gives psi in Wb (not divided by 2*pi), with psi[i_R, i_Z].
    plasma_current has the physical sign. psi, the eqdsk_* profiles and the
    EQDSK header stay in the frame of the NSFsim library, where Ip > 0; GPEC
    does not use the sign of psi or q.

    All profiles end at NSFsim's boundary psi_boundary, the surface at
    psi_N = 0.995 of the separatrix, thus the state also ends there.
    The last point of psi_profile is on this boundary, but its value is
    psi_separatrix, thus psi_N_kinetic is psi_profile normalized with its own
    first and last value.

    NSFsim gives the kinetic profiles on 24 rho_tor points, with psi_profile
    [Wb] at these points: densities in 1e19 m^-3, temperatures in eV. NSFsim
    gives no rotation, thus omega_E is zero.
    """
    with h5py.File(path, "r") as f:
        s = {key: value[step] for key, value in f["history/state"].items()}

    psi_profile = s["psi_profile"]
    psi_N = (psi_profile - psi_profile[0]) / (psi_profile[-1] - psi_profile[0])

    return StabilityPlasmaState(
        R=s["x_psi"],
        Z=s["y_psi"],
        psi=s["psi"].T / (2 * np.pi),  # (R, Z) -> (Z, R), Wb -> Wb/rad
        psi_axis=s["psi_axis"] / (2 * np.pi),
        psi_boundary=s["psi_boundary"] / (2 * np.pi),
        Ip=s["plasma_current"],
        F=s["eqdsk_data_fpol_out"],  # on a uniform psi_N grid (eqdsk_data_psix_out)
        q=s["eqdsk_data_qpsi_out"],
        pressure=s["eqdsk_data_pres_out"],
        psi_N_kinetic=psi_N,
        ne=s["electron_density_profile"] * 1e19,  # 1e19 m^-3 -> m^-3
        Te=s["electron_temperature_profile"] / 1000,  # eV -> keV
        Ti=s["ion_temperature_profile"] / 1000,  # eV -> keV
        omega_E=np.zeros_like(psi_N),
        Z_eff=s["zeff_profile"],
    )


def tearing_2_1(result):
    """The text of the tearing values of the 2/1 surface; 'n/a' when the domain has no 2/1 surface (q > 2 everywhere).

    With two 2/1 surfaces (reversed shear), the text gives both, each with its psi_N.
    """
    surfaces = result.surfaces(2, 1)
    if not surfaces:
        return "2/1 n/a"
    texts = []
    for s in surfaces:
        place = f"2/1 at psi_N {s.psi_N:.3f}" if len(surfaces) > 1 else "2/1"
        values = {"delta_prime_rs": s.delta_prime_rs, "delta_crit": s.delta_crit, "delta_eff": s.delta_eff}
        texts.append(f"{place} " + ", ".join(f"{name} {'n/a' if v is None else f'{v:+.2f}'}"
                                             for name, v in values.items()))
    return "; ".join(texts)


if __name__ == "__main__":
    model = load_gpec()
    runs = [(7, GPECConfig()), (13, GPECConfig()), (13, GPECConfig(wall="ideal_conformal"))]
    for step, config in runs:
        state = history_state(HISTORY_FILE, step)
        result = run_gpec(state, model, config)
        print(f"step {step}, wall {config.wall}: {result.stability}, delta_W {result.delta_W:+.6f}, "
              f"beta_N {result.beta_N:.6f}, q0 {result.q0:.6f}, {tearing_2_1(result)}")
