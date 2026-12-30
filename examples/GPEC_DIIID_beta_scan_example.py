"""Find the ideal n = 1 no-wall beta limit of the prepared DIII-D scans with the in-memory GPEC interface.

The script runs every point of the two equilibrium families in DIIID/
(NSFsim: 14 points of one history file, TokaMaker: 8 g-files) in the scan
order of their manifests, without a wall. beta_limit gives the first
stable-to-unstable bracket of each family and the zero of delta_W in it. For
the unstable point of the bracket, or for the point where the scan stopped,
the script tells why the point is unstable. No file is written. The run takes
about 6 minutes.

Needs GPEC (git submodule dependencies/GPEC). Run from the repository root:
    uv run python examples/GPEC_DIIID_beta_scan_example.py
"""
import tomllib
from pathlib import Path

from GPEC_DIIID_geqdsk_example import geqdsk_state
from GPEC_DIIID_history_example import history_state
from plasma_limits.mhd_stability.GPEC_interface import beta_limit, load_gpec, run_gpec

DIIID_DIR = Path(__file__).parent / "DIIID"


def instability_reason(result):
    """Why a GPECResult is unstable or inconclusive, as text."""
    if result.stability == "inconclusive":
        return "inconclusive: a numerical check failed, GPEC gave no crossing count, or delta_W is marginal"
    if result.internal_crossings > 0:
        where = ", ".join(f"psi_N {psi_N:.3f} (q {q:.2f})" for psi_N, q in result.crossings)
        return f"fixed-boundary mode, zero crossing at {where}"
    return (f"free-boundary n = {result.config.n} mode, dominant m = {result.mode_m} ({result.mode_m_share:.0%}), "
            f"delta_W plasma {result.delta_W_plasma:+.3f}, vacuum {result.delta_W_vacuum:+.3f}")


def scan_points(family):
    """The points of one family in scan order, as a list of (id, multiplier, StabilityPlasmaState)."""
    manifest = tomllib.loads((DIIID_DIR / "inputs" / f"{family}.toml").read_text())
    points = []
    for point in manifest["points"]:
        if "history" in manifest:
            state = history_state(DIIID_DIR / manifest["history"], point["step"])
        else:
            state = geqdsk_state(DIIID_DIR / point["equilibrium"])
        points.append((point["id"], point["multiplier"], state))
    return points


def scan(family, model):
    """Run all points of one family and print one line per point and the beta limit.

    Returns the points of scan_points and the BetaLimit.
    """
    points = scan_points(family)
    ids = [point_id for point_id, _, _ in points]
    results = []
    for point_id, multiplier, state in points:
        result = run_gpec(state, model)
        results.append(result)
        print(f"{family} {point_id} x{multiplier:.3f}: {result.stability}, "
              f"delta_W {result.delta_W:+.4f}, beta_N {result.beta_N:.4f}, "
              f"crossings {result.internal_crossings}, m {result.mode_m}", flush=True)

    limit = beta_limit([r.beta_N for r in results], [r.delta_W for r in results], [r.stability for r in results],
                       [r.internal_crossings for r in results])
    if limit.status == "bracketed":
        low, high = limit.points
        print(f"{family} limit: beta_N {limit.beta_N:.4f}, between {ids[low]} and {ids[high]}; "
              f"{ids[high]}: {instability_reason(results[high])}")
    elif limit.points and results[limit.points[0]].stability != "stable":
        i = limit.points[0]
        print(f"{family} limit: {limit.status} at {ids[i]}; {ids[i]}: {instability_reason(results[i])}")
    else:
        print(f"{family} limit: {limit.status}")
    return points, limit


if __name__ == "__main__":
    model = load_gpec()
    for family in ("nsfsim", "tokamaker"):
        scan(family, model)
