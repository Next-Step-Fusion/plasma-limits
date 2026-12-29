"""Find the ideal n = 1 beta limits and 2/1 tearing values of DIII-D 147131 at 2300 ms with TokaMaker and GPEC.

TokaMaker reconstructs the equilibrium from the kinetic EFIT g-file and the
kinetic profiles in DIIID/tokamaker_147131/. Then it solves it again at
multiples (fractions) of the thermal pressure from the kinetic profiles, at
fixed Ip, plasma shape and current density profile j_phi(psi_N).
tokamaker_state takes the arrays of each solution from TokaMaker into a
StabilityPlasmaState, with the kinetic profiles of the .kin file (the
density scaled with the pressure), and GPEC runs on it. The script scans the
pressure without a wall and with an ideal conformal wall (standoff 0.5) and
prints the beta limit of each scan. For each stable point it also prints
Delta' (per r_s), Delta_crit and Delta_eff of the 2/1 surface. A point
where the TokaMaker solve does not converge is skipped. No file is written.
The run takes about 7 minutes.

Needs TokaMaker (OpenFUSIONToolkit 26.9 of the optional dependency group
tokamaker: uv sync --group tokamaker) and GPEC (git submodule
dependencies/GPEC). The script loads GPEC before it imports
OpenFUSIONToolkit: the libgfortran of the OpenFUSIONToolkit wheel is older
than the libgfortran that Julia needs. OpenFUSIONToolkit imports h5py, and
h5py must be imported before Julia starts. Run from the repository root:
    uv run python examples/GPEC_TokaMaker_example.py
"""
from pathlib import Path

import h5py  # noqa: F401
import numpy as np
import pandas as pd

from GPEC_DIIID_beta_scan_example import instability_reason
from GPEC_DIIID_history_example import tearing_2_1
from plasma_limits.mhd_stability.GPEC_interface import GPECConfig, StabilityPlasmaState, beta_limit, load_gpec, run_gpec

DATA_DIR = Path(__file__).parent / "DIIID" / "tokamaker_147131"
COIL_NAMES = ["ECOILA", "ECOILB", "F1A", "F2A", "F3A", "F4A", "F5A", "F6A", "F7A", "F8A", "F9A",
              "F1B", "F2B", "F3B", "F4B", "F5B", "F6B", "F7B", "F8B", "F9B"]
ELEMENTARY_CHARGE = 1.602176634e-19  # C
Z_EFF = 1.5  # the .kin file has no Z_eff


class PressureScan:
    """A TokaMaker model of 147131 that solves the equilibrium at a multiple of the thermal pressure.

    Ip, the plasma shape and j_phi(psi_N) of the reconstruction stay fixed.
    """

    def __init__(self, gfile, kinetics_file, mesh_file):
        # OpenFUSIONToolkit must be imported after load_gpec (see the module docstring).
        from OpenFUSIONToolkit import OFT_env
        from OpenFUSIONToolkit.TokaMaker import TokaMaker
        from OpenFUSIONToolkit.TokaMaker.meshing import load_gs_mesh
        from OpenFUSIONToolkit.TokaMaker.util import get_jphi_from_GS, read_eqdsk

        eqdsk = read_eqdsk(str(gfile))
        kinetics = pd.read_csv(kinetics_file, sep=r"\s+")
        self.ip = abs(eqdsk["ip"])
        self.psi_N = kinetics["psi"].to_numpy()
        self.ne = kinetics["ne(m^-3)"].to_numpy()
        self.Te = kinetics["te(eV)"].to_numpy() / 1000.0
        self.Ti = kinetics["ti(eV)"].to_numpy() / 1000.0
        self.omega_E = kinetics["wexb(rad/s)"].to_numpy()
        self.thermal_pressure = ELEMENTARY_CHARGE * (kinetics["ne(m^-3)"] * kinetics["te(eV)"]
                                                     + kinetics["ni(m^-3)"] * kinetics["ti(eV)"]).to_numpy()

        # One thread: with more threads the solution changes in the 6th digit from run to run, and Delta' by about 1 %.
        self.gs = TokaMaker(OFT_env(nthreads=1))
        mesh_pts, mesh_lc, mesh_reg, coil_dict, cond_dict = load_gs_mesh(str(mesh_file))
        self.gs.setup_mesh(r=mesh_pts, lc=mesh_lc, reg=mesh_reg)
        self.gs.setup_regions(cond_dict=cond_dict, coil_dict=coil_dict)
        self.gs.setup(order=2, F0=abs(eqdsk["rcentr"] * eqdsk["bcentr"]))

        # Reconstruction: the EFIT boundary as isoflux constraint, FF' and p' of the g-file.
        self.gs.set_coil_vsc({"F9A": 1.0, "F9B": -1.0})
        self.gs.set_targets(Ip=self.ip, pax=eqdsk["pres"][0])
        boundary = eqdsk["rzout"].copy()
        self.gs.set_isoflux_constraints(boundary, weights=50.0 * np.ones(boundary.shape[0]))
        reg_terms = [self.gs.coil_reg_term({name: 1.0}, target=0.0, weight=1.0) for name in COIL_NAMES]
        reg_terms.append(self.gs.coil_reg_term({"#VSC": 1.0}, target=0.0, weight=1.0e-2))
        self.gs.set_coil_reg(reg_terms=reg_terms)
        psi_N_eqdsk = np.linspace(0.0, 1.0, len(eqdsk["ffprim"]))
        self.gs.set_profiles(
            ffp_prof={"type": "linterp", "x": self.psi_N, "y": np.interp(self.psi_N, psi_N_eqdsk, eqdsk["ffprim"])},
            pp_prof={"type": "linterp", "x": self.psi_N, "y": np.interp(self.psi_N, psi_N_eqdsk, eqdsk["pprime"])})
        self.gs.init_psi(1.7, 0.0, 0.6, 1.8, 0.4)
        self.gs.solve()

        # j_phi of the reconstruction; flux-surface averages are not defined at the axis and the separatrix.
        psi_N_inner = np.clip(self.psi_N, 1.0e-3, 1.0 - 1.0e-3)
        _, F, F_prime, _, p_prime = self.gs.get_profiles(psi=psi_N_inner)
        _, _, averages, _, _, _ = self.gs.get_q(psi=psi_N_inner)
        self.jphi = get_jphi_from_GS(F * F_prime, p_prime, averages["<R>"], averages["<1/R>"])

    def solve(self, fraction):
        """Solve the equilibrium with fraction * thermal pressure; return TokaMaker's beta_N [%]."""
        pressure = fraction * self.thermal_pressure
        psi_boundary, psi_axis = self.gs.psi_bounds
        p_prime = np.gradient(pressure, self.psi_N, edge_order=2) / (psi_axis - psi_boundary)
        self.gs.set_targets(Ip=self.ip, pax=pressure[0])
        self.gs.set_profiles(pp_prof={"type": "linterp", "x": self.psi_N, "y": p_prime},
                             ffp_prof={"type": "jphi-linterp", "x": self.psi_N, "y": self.jphi})
        self.gs.solve()
        return self.gs.get_stats()["beta_n"]

    def kinetic_profiles(self, fraction):
        """The kinetic fields of StabilityPlasmaState at fraction * thermal pressure.

        The density scales with the pressure; the temperatures and omega_E stay.
        """
        return {"psi_N_kinetic": self.psi_N, "ne": fraction * self.ne, "Te": self.Te, "Ti": self.Ti,
                "omega_E": self.omega_E, "Z_eff": np.full_like(self.psi_N, Z_EFF)}


def tokamaker_state(gs, kinetic_profiles, n_grid=257):
    """The StabilityPlasmaState of the current TokaMaker solution, from its arrays in memory.

    kinetic_profiles is the dict of PressureScan.kinetic_profiles.

    The R, Z grid is the default grid of TokaMaker's save_eqdsk: the limiter
    extent plus 5 % on each side. psi is in Wb/rad. q is taken at
    psi_N = 1e-3 for the axis and at 0.999 for the separatrix, where it is
    not defined.
    """
    limiter = gs.lim_contour
    R_ends = np.array([limiter[:, 0].min(), limiter[:, 0].max()])
    Z_ends = np.array([limiter[:, 1].min(), limiter[:, 1].max()])
    R = np.linspace(*(R_ends + np.array([-0.05, 0.05]) * (R_ends[1] - R_ends[0])), n_grid)
    Z = np.linspace(*(Z_ends + np.array([-0.05, 0.05]) * (Z_ends[1] - Z_ends[0])), n_grid)
    RR, ZZ = np.meshgrid(R, Z)
    psi = gs.get_field_eval("psi").eval(np.column_stack([RR.ravel(), ZZ.ravel()]))[:, 0].reshape(RR.shape)
    psi_boundary, psi_axis = gs.psi_bounds
    psi_N = np.linspace(0.0, 1.0, n_grid)
    _, F, _, pressure, _ = gs.get_profiles(psi=psi_N)
    _, q, *_ = gs.get_q(psi=np.clip(psi_N, 1.0e-3, 1.0 - 1.0e-3))
    return StabilityPlasmaState(R=R, Z=Z, psi=psi, psi_axis=psi_axis, psi_boundary=psi_boundary,
                                Ip=gs.get_globals()[0], F=F, q=q, pressure=pressure, **kinetic_profiles)


def pressure_scan(scan, model, label, fractions, config):
    """Run GPEC at each pressure fraction; print one line per point and the beta limit of the scan.

    Only stable points get the 2/1 tearing values: Delta' has no meaning at an ideal-unstable point.
    """
    solved, results = [], []
    for fraction in fractions:
        try:
            beta_N_tokamaker = scan.solve(fraction)
        except ValueError:
            print(f"{label} fraction {fraction:.2f}: TokaMaker did not converge, skipped", flush=True)
            continue
        kinetic_profiles = scan.kinetic_profiles(fraction)
        state = tokamaker_state(scan.gs, kinetic_profiles)
        result = run_gpec(state, model, config)
        solved.append(fraction)
        results.append(result)
        tearing = f", {tearing_2_1(result)}" if result.stability == "stable" else ""
        print(f"{label} fraction {fraction:.2f}: {result.stability}, delta_W {result.delta_W:+.6f}, "
              f"beta_N {result.beta_N:.4f} (TokaMaker {beta_N_tokamaker:.4f}), q0 {result.q0:.4f}{tearing}", flush=True)

    limit = beta_limit([r.beta_N for r in results], [r.delta_W for r in results], [r.stability for r in results],
                       [r.internal_crossings for r in results])
    if limit.status == "bracketed":
        low, high = limit.points
        print(f"{label} limit: beta_N {limit.beta_N:.4f}, between fraction {solved[low]:.2f} and {solved[high]:.2f}; "
              f"fraction {solved[high]:.2f}: {instability_reason(results[high])}")
    else:
        print(f"{label} limit: {limit.status}")


if __name__ == "__main__":
    model = load_gpec()
    scan = PressureScan(DATA_DIR / "g147131.02300_DIIID_KEFIT", DATA_DIR / "g147131.02300_DIIID_KEFIT_corrected.kin",
                        DATA_DIR / "DIIID_mesh.h5")
    pressure_scan(scan, model, "no wall", np.linspace(1.0, 1.8, 8), GPECConfig())
    pressure_scan(scan, model, "wall", np.linspace(1.0, 2.8, 10),
                  GPECConfig(wall="ideal_conformal", standoff_fraction=0.5))
