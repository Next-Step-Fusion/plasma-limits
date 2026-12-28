# Ideal MHD stability with GPEC

`plasma_limits.mhd_stability.GPEC_interface` runs GPEC (GeneralizedPerturbedEquilibrium.jl) for one
equilibrium and returns an ideal MHD stability verdict for one toroidal mode number n. The README
tells how to install and use it. This page tells what the result means, which settings it depends
on, and which reference values the examples give.

## Meaning of the result

`GPECResult.stability` has one of three values:

- `unstable`: the free-boundary energy delta_W is less than -1e-8, or the fixed-boundary criterion
  has a zero crossing inside the radial domain (`internal_crossings` > 0). A crossing makes the
  verdict `unstable` also when delta_W > 0: after a crossing, delta_W does not give the stability
  of the free-boundary mode.
- `inconclusive`: a value is not finite, a numerical check fails (relative antisymmetric part of
  the plasma or vacuum energy matrix, or relative imaginary part of delta_W, at 1e-3 or more),
  GPEC gave no crossing count, or |delta_W| <= 1e-8. The basis of the two thresholds (from PR #5)
  is not documented.
- `stable`: none of the above.

A verdict is only for its n, its wall and its radial domain. `stable` does not include other n,
tearing modes, resistive-wall modes or the plasma outside the domain, and it is not a convergence
check. delta_W has the normalization of GPEC (not joules), and beta_N is the normalized beta of
GPEC's equilibrium (percent · m · T / MA).

To tell why a point is unstable, `GPECResult` also gives:

- `crossings`: psi_N and q of each counted crossing (GPEC gives psi_N to 3 decimals);
- `mode_m`, `mode_m_share`: the poloidal mode number with the largest share of the least stable
  free-boundary mode, and that share;
- `delta_W_plasma`, `delta_W_vacuum`: the plasma and vacuum parts of delta_W.

In the DIII-D examples, the unstable points without crossings have a free-boundary n = 1 mode with
m = 6 to 8. In the cases that were checked, this m is above q at the end of the domain (5.2): an
external kink.

`beta_limit` uses the sign of delta_W between two points of a scan. It stops the scan at an
`inconclusive` point (`blocked_by_failed_screening`) and at a crossing
(`fixed_boundary_unstable`) at or before the bracket. The interpolated beta_N is not an additional
equilibrium: the resolution of the limit is the spacing of the scan.

## Radial domain and settings

The defaults of `GPECConfig` are the baseline settings of the DIII-D scans of PR #5, with Riccati
integration and `singfac_min=1e-4` (the riccati preset of PR #5): adaptive radial grid with `psi_accuracy=1e-3`, `mtheta=514`, eight extra poloidal
harmonics on each side, `psilow=1e-4`, `qlow=1.02`. Fixed values: `psihigh=0.995`, and the domain
ends before the last rational surface near the edge (`rational_offset_fraction=0.2`). Thus the
inner core (where q < `qlow`, if q0 < `qlow`) and the edge outside `psi_N_end` (about 0.983 for the
DIII-D cases) are not solved and are not shown to be stable. `psi_N_start` and `psi_N_end` of the
result give the solved domain.

The `GPECConfig` docstring gives two finer settings (fine, core) to check that a limit
does not depend on the resolution.

## Wall model

`wall="ideal_conformal"` is a perfectly conducting wall at a constant distance from the plasma
boundary, `standoff_fraction` (default 0.5) times the minor radius. It is a model wall, not the
contour of a machine vessel. A wall with a finite resistivity (resistive-wall modes) is not
calculated.

## Reference values

GPEC `v2.0.1-137-gd2b960296`, Julia 1.11.9, n = 1, default settings, no wall unless stated.

| Case | beta_N limit | Bracket (beta_N) | Earlier value |
|---|---|---|---|
| NSFsim DIII-D family (`examples/DIIID/`) | 2.2558 | 2.2407 – 2.2970 | 2.2558 (PR #5, GPEC `f3dac441`) |
| TokaMaker 147131 family (`examples/DIIID/`) | 2.3253 | 2.3129 – 2.4922 | 2.3253 (PR #5) |
| TokaMaker 147131, `GPEC_TokaMaker_example.py`, no wall | 2.3253 | 2.3129 – 2.4922 | 2.34 (PR #2 notebook) |
| same, ideal conformal wall, standoff 0.5 | 3.6102 | 3.4696 – 3.7783 | 3.45 (PR #2 notebook) |

- With the fine and core settings, the two family limits change by less than 0.1 %
  (`GPEC_DIIID_resolution_check_example.py`).
- The example uses OpenFUSIONToolkit 26.9 from PyPI (dependency group `tokamaker`). Its no-wall
  scan and the prepared TokaMaker family (TokaMaker 26.6.dev26) are the same pressure scan of the
  same reconstruction, and they give the same limit. Other OpenFUSIONToolkit versions give
  different equilibria: a build of `main` of 2026-12-26 gives 2.2923 (no wall) and 3.1738 (wall).
  The PR #2 notebook used GPEC `4f54bd2e9`, Riccati integration and a fixed radial grid of 257
  points, so it is not an exact reference.
- With OpenFUSIONToolkit 26.9, all points of the two scans converge. In the wall scan, delta_W at
  the pressure fraction 2.2 (+0.155) is larger than at 2.0 (+0.111). At 2.2 the solved domain
  goes to psi_N 0.995 (0.985 at 2.0), and the dominant mode changes from m = 6 to m = 7. The
  notebook gives -0.016 at 2.2, thus its wall limit is 4.4 % below the limit of the example.
- The prepared TokaMaker g-files have FPOL in single precision. GPEC warns that this puts noise
  on the tearing index Delta' (its effect on delta_W was not measured). The example takes F from
  TokaMaker in memory, in double precision.

## Not in this interface

- Tearing stability (Delta', Delta_crit) and kinetic effects.
- A wall from a machine contour (GPEC reads a wall contour only from a file).
- A root search for the beta limit. The examples use fixed scans.
