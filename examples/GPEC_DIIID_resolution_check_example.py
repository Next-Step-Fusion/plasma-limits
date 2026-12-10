"""Check the beta limits of the prepared DIII-D scans against finer GPEC settings (ideal MHD, n = 1, no wall).

The script runs the scans of GPEC_DIIID_beta_scan_example.py again to find
the bracket of each family. Then it runs the two bracket points with three
finer settings (fine, core, riccati; see the GPECConfig docstring) and gets
one beta limit from each. If the spread of the four limits is less than
1 % of the baseline limit, the limit does not depend on the resolution.
No file is written. The run takes about 10 minutes.

Needs GPEC (git submodule dependencies/GPEC). Run from the repository root:
    uv run python examples/GPEC_DIIID_resolution_check_example.py
"""
import dataclasses

from GPEC_DIIID_beta_scan_example import DIIID_DIR, scan
from GPEC_DIIID_geqdsk_example import geqdsk_state
from plasma_limits.mhd_stability.GPEC_interface import GPECConfig, beta_limit, load_gpec, run_gpec

SPREAD_TOLERANCE = 0.01  # relative spread of the limits that passes the check


def check_configs():
    """The fine, core and riccati settings of the GPECConfig docstring."""
    fine = dataclasses.replace(GPECConfig(), psi_accuracy=2.5e-4, mtheta=1028, delta_mlow=12, delta_mhigh=12)
    return {"fine": fine,
            "core": dataclasses.replace(fine, psilow=1e-5),
            "riccati": dataclasses.replace(fine, algorithm="Riccati", singfac_min=1e-4)}


def resolution_check(family, points, baseline, model):
    """Run the bracket points with each check config and print the limits, their spread and the status."""
    bracket_points = [points[i] for i in baseline.points]
    states = [geqdsk_state(DIIID_DIR / point["equilibrium"]) for point in bracket_points]
    limits = [baseline.beta_N]
    for name, config in check_configs().items():
        results = [run_gpec(state, model, config) for state in states]
        for point, result in zip(bracket_points, results):
            print(f"{family} {name} {point['id']}: {result.stability}, delta_W {result.delta_W:+.4f}, "
                  f"beta_N {result.beta_N:.4f}", flush=True)
        limit = beta_limit([r.beta_N for r in results], [r.delta_W for r in results], [r.stability for r in results],
                           [r.internal_crossings for r in results])
        if limit.status != "bracketed":
            print(f"{family} resolution: check_not_bracketed ({name}: {limit.status})")
            return
        print(f"{family} {name} limit: beta_N {limit.beta_N:.4f}, bracket {limit.bracket[0]:.4f} - "
              f"{limit.bracket[1]:.4f}")
        limits.append(limit.beta_N)
    spread = (max(limits) - min(limits)) / abs(baseline.beta_N)
    status = "passed" if spread <= SPREAD_TOLERANCE else "resolution_sensitive"
    print(f"{family} resolution: spread {spread:.2e}, {status}")


if __name__ == "__main__":
    model = load_gpec()
    for family in ("nsfsim", "tokamaker"):
        points, baseline = scan(family, model)
        if baseline.status != "bracketed":
            print(f"{family} resolution: no baseline bracket ({baseline.status})")
            continue
        resolution_check(family, points, baseline, model)
