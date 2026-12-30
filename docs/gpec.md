# MHD stability with GPEC

`plasma_limits.mhd_stability.GPEC_interface` runs GPEC (GeneralizedPerturbedEquilibrium.jl) for one
equilibrium and returns an ideal MHD stability verdict for one toroidal mode number n, and the
tearing values of each rational surface of that n. The README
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
  GPEC gave no crossing count, or |delta_W| <= 1e-8 without a crossing. The first three
  conditions come before the `unstable` rule. The basis of the two thresholds (from PR #5) is not
  documented.
- `stable`: none of the above.

A verdict is only for its n, its wall and its radial domain. `stable` does not include other n,
tearing modes, resistive-wall modes or the plasma outside the domain, and it is not a convergence
check. delta_W has the normalization of GPEC (not joules), and beta_N is the normalized beta of
GPEC's equilibrium (percent · m · T / MA).

GPEC's count of the zero crossings can be wrong. GPEC looks for a sign change of the criterion between
two radial steps and confirms it with a linear interpolation over the step. This test can reject a real
crossing or accept a pole, and a crossing and a pole in the same step give no sign change. If GPEC
misses all crossings and delta_W > 0, the verdict is `stable`, which is then wrong, and no warning
tells this. On synthetic states with one crossing each (mixtures and extrapolations of DIII-D
equilibria; crossings from an independent finite-element count), the default settings miss it in 11 of
27 states for n = 1 and in 13 of 18 for n = 2, all with delta_W > 0.

`algorithm="Forward"` can find a crossing that the default Riccati misses, but it can also miss one or
count a pole: it is a check, not a proof. Example: TokaMaker `case_04` with the pressure multiplied by
1.85 (a synthetic state, beta_N 3.9, n = 1) has two crossings; Forward counts both, Riccati one. On the
two prepared DIII-D families (n = 1, no wall), GPEC and the finite-element count give no crossing at
any point.

To tell why a point is unstable, `GPECResult` also gives:

- `crossings`: psi_N and q of each counted crossing (GPEC gives psi_N to 3 decimals);
- `mode_m`, `mode_m_share`: the poloidal mode number with the largest share of the least stable
  free-boundary mode, and that share;
- `delta_W_plasma`, `delta_W_vacuum`: the plasma and vacuum parts of delta_W.

In the two prepared DIII-D families, the unstable points have a free-boundary n = 1 mode with m = 6.
This m is above q at the end of the domain (5.2): an external kink.

`beta_limit` uses the sign of delta_W between two points of a scan. It stops the scan at an
`inconclusive` point (`blocked_by_failed_screening`) and at a crossing
(`fixed_boundary_unstable`) at or before the bracket. The interpolated beta_N is not an additional
equilibrium: the resolution of the limit is the spacing of the scan.

## Tearing values

`GPECResult.rational_surfaces` gives one `RationalSurface` for each rational surface q = m/n of the
solved domain, core to edge:

- `delta_prime`: the tearing stability index Delta' of the surface, from the Riccati solve, per
  psi_N (the normalization of GPEC). Positive Delta' drives tearing. With `algorithm="Forward"`
  GPEC gives no Delta', and the value is None. It is also None when GPEC's Delta' matrix does not
  match the surface list; then `GPECResult.warnings` tells this.
- `r_s`: the minor radius of the surface [m], from the equilibrium only:
  r_s = sqrt(R_axis/pi * I), with I the integral of dA/R over the cross-section inside the surface.
  See "The radius r_s" below.
- `delta_prime_rs`: the same Delta', referenced to r_s (x = (r - r_s)/r_s). The interface converts
  it with GPEC's formula: K^(2*alpha) * `delta_prime`, with K = r_s * dpsi_N/dr and alpha the
  Mercier exponent. It needs only the equilibrium.
- `delta_crit`: the Glasser threshold Delta_crit of GPEC's SLAYER inner-layer model
  (`GPECConfig.delta_crit_model`, `fitzpatrick` or `toroidal`), referenced to r_s.
- `delta_eff = delta_prime_rs - delta_crit`. Positive means that the classical tearing mode is
  unstable by the Glasser criterion, if `delta_crit` is not negative (see the limits below).

`delta_crit` and `delta_eff` need the kinetic profiles of `StabilityPlasmaState` (`psi_N_kinetic`,
`ne`, `Te`, `Ti`, `omega_E`, `Z_eff`); without them they are None. `r_s` and `delta_prime_rs` do not
need them. Do not subtract Delta_crit from the psi_N value `delta_prime`: the two values then have
different references, and the sign of the difference can be wrong. The PR #2 notebook did this: at
the TokaMaker point of the table below (no wall) it gives Delta_eff -9.77; per r_s it is -11.90.

`result.surfaces(2, 1)` gives a tuple of the 2/1 surfaces, core to edge; it is empty if the solved
domain has none. With reversed shear, q = m/n can occur at two psi_N, and the tuple then has two
surfaces.

The radius r_s:

- If F is constant inside the surface, r_s is rho_tor = sqrt(Phi/(pi*B0)) for B0 = |F|/R_axis, with
  Phi the toroidal flux. For B0 = |F|/R_ref, rho_tor = r_s * sqrt(R_ref/R_axis). A change of F with
  psi_N makes these relations approximate. On the DIII-D cases (measured), r_s/rho_tor is
  0.995-1.003 for B0 = F_edge/R_axis and 1.010-1.036 for B0 = F_edge/R_mean.
- To find the surface on another radial grid, use `psi_N`.
- `delta_prime_rs / r_s` is Delta' in 1/m only when alpha = 1/2 (zero pressure gradient).
- r_s depends weakly on `GPECConfig.psilow`, because GPEC starts the flux integral there. On the
  DIII-D cases (measured), r_s is low by 2.5e-5 to 1.8e-4 (relative) at the default 1e-4, and by
  0.3-0.6 % at 1e-2.

Limits of the tearing values:

- Near the ideal limit, Delta' goes to infinity (the ideal-kink pole). In the TokaMaker no-wall
  scan, Delta'(2/1) is 9.7 at pressure fraction 1.00 and 352 at 1.46, next to the limit. There, a
  small change of the equilibrium or of the grid changes Delta' much. At an ideal-unstable point,
  Delta' has no meaning.
- Delta' of the surfaces near the edge is not reliable: for the 5/1 and 6/1 surfaces at
  psi_N >= 0.97 of its DIII-D-like SLAYER example, GPEC calls it "excessively large and likely
  invalid" (the layer model is for surfaces nearer the core). Surfaces outside the solved domain are
  not given. For n = 1 the number of surfaces is about q(psi_N 0.995) - 1.2.
- Delta' of the TokaMaker states changes by about 1 % when the equilibrium changes by about 1e-6
  (for example, with the number of OpenMP threads of TokaMaker). Finer TokaMaker tolerances and
  finer GPEC grids do not make this smaller. Thus Delta' of these states is good to about 1 %.
  `GPEC_TokaMaker_example.py` runs TokaMaker on one thread, so that its output is the same in
  each run.
- Delta' is sensitive to very small changes of the input. Measured on NSFsim history step 7, with
  relative white noise on one field and one run for each case. Delta' (psi_N) of the 2/1 and 3/1
  surfaces:

  | Noise | Delta'(2/1) | Delta'(3/1) |
  |---|---|---|
  | none | 56.30 | 14.88 |
  | psi, 1e-8 | 56.22 | 14.86 |
  | psi, 1e-6 | 56.23 | 14.86 |
  | F, 1e-6 | 58.07 | 17.09 |

  Some states are much more sensitive. In the same state with q scaled by 2.32 (a synthetic state),
  noise of 1e-8 on psi changes Delta'(3/1), near the axis, from 520 to 147.
  Noise of 1e-6 or 1e-2 on q does not change Delta', because GPEC does not use q
  (1e-2 can give the q warning).
- The end of the solved domain moves in steps with the edge q (see "Radial domain and settings").
  Thus the number of surfaces, delta_W and Delta' can jump between two time steps of a coupled run.
- `fitzpatrick` Delta_crit is the finite-chi_perp form Delta_crit = -sqrt(2) * pi^1.5 * D_R / W_d,
  with D_R = E + F + H^2 the resistive interchange index (F is here a coefficient of
  Glasser-Greene-Johnson, not R*B_phi) and W_d the width, in units of r_s, where parallel and
  perpendicular heat transport balance. For W_d, GPEC's source refers to Fitzpatrick, Phys. Plasmas
  2, 825 (1995), Sec. VII, and to Fitzpatrick, Phys. Plasmas 32, 062509 (2025).
- Delta_crit is negative when D_R > 0 (resistive interchange). Then Delta_eff can be positive also
  when Delta' is negative, so Delta_eff > 0 alone does not show a tearing drive: look at the sign of
  `delta_prime_rs`.
- Delta_eff < 0 does not mean that the surface is stable to neoclassical tearing modes: this model
  has no bootstrap current drive.
- `fitzpatrick` Delta_crit uses only n_e, T_e, Z_eff, the electron `chi_perp` and the geometry at
  the surface. `ion_mass` has no effect. The two models give different values: for NSFsim history
  step 7, Delta_crit(2/1) is 57.76 (`fitzpatrick`) and 52.61 (`toroidal`).
- Rotation does not enter Delta_crit or Delta_eff, with both models. `omega_E` is a required kinetic
  profile, but only parts of GPEC that this interface does not call use it (for example, the tearing
  growth rates). The NSFsim histories have no rotation; the history reader sets omega_E to 0.
- Before it calculates Delta_crit, GPEC checks the layer model with the gradients of n_e, T_e and
  T_i. These checks can reject profiles that pass the checks of `StabilityPlasmaState`, for
  example a hollow n_e with T_i that falls faster than T_e. The checks are per surface: only a
  rejected surface has no `delta_crit` and `delta_eff` (None). The ideal result, `delta_prime`,
  `delta_prime_rs` and the other surfaces stay. `GPECResult.warnings` gives one text for each
  rejected surface: `Delta_crit not computed at m/n: reason`. At profiles that are almost flat at
  a surface, round-off decides if the checks pass. The `.kin` profiles of the TokaMaker example
  (with a pedestal) and the NSFsim profiles pass at all points.
- Delta_eff is not a growth rate. The diamagnetic and rotation effects of the layer and the
  coupling between surfaces are not included.

## Radial domain and settings

GPEC computes its own q from psi(R, Z) and F. It does not use the `q` array of
`StabilityPlasmaState`: `qlow`, `GPECResult.q0` and the surfaces refer to GPEC's q. `run_gpec`
compares |q| of that array with GPEC's q at psi_N 0.05 to 0.90. If the largest relative difference is
more than 1 %, `GPECResult.warnings` gives it and its psi_N; the surfaces can then be at another psi_N
than in that array. The verdict and the other values do not change.

psi_N is 1 at `psi_boundary`, and F, q, pressure and the kinetic profiles must end on this surface. In
the NSFsim history of `examples/DIIID/`, they end at NSFsim's boundary, the surface at psi_N 0.995 of
the separatrix. Thus `history_state` (`GPEC_DIIID_history_example.py`) gives this boundary as
`psi_boundary`. With the separatrix value instead, the q warning appears (1.7 % at history step 7).

The defaults of `GPECConfig` are the baseline settings of the DIII-D scans of PR #5, with Riccati
integration and `singfac_min=1e-4` (the riccati preset of PR #5): adaptive radial grid with
`psi_accuracy=1e-3`, `mtheta=514`, eight extra poloidal harmonics on each side, `psilow=1e-4`,
`qlow=1.02`.

Fixed values: `psihigh=0.995` and `rational_offset_fraction=0.2`. The domain ends at
q = (k + 0.2)/n, with k the largest integer for which this q is not above q(psi_N 0.995). Thus it
ends a little outside the rational surface k/n, and a rational surface less than 0.2/n in q below
the edge value is not included.

The inner core (where q < `qlow`, if q0 < `qlow`) and the edge outside `psi_N_end` (for n = 1, 0.979 to 0.988
for the NSFsim cases and 0.985 to 0.995 for the TokaMaker cases) are not solved and are not shown to be
stable. `psi_N_start` and `psi_N_end` of the result give the solved domain.

The `GPECConfig` docstring gives two finer settings (fine, core) to check that a limit
does not depend on the resolution.

## Wall model

`wall="ideal_conformal"` is a perfectly conducting wall at a constant distance from the plasma
boundary, `standoff_fraction` (default 0.5) times the minor radius. It is a model wall, not the
contour of a machine vessel. A wall with a finite resistivity (resistive-wall modes) is not
calculated.

## Parallel jobs

One process runs one GPEC case at a time. For parallel runs, use a pool of processes; each worker
loads GPEC once and keeps the model for all its runs:

```python
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import h5py  # only if the job uses h5py: import it before Julia starts
from plasma_limits.mhd_stability.GPEC_interface import load_gpec, run_gpec

def start_worker():
    global model
    model = load_gpec()

def run(state):
    return run_gpec(state, model)

if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"  # the workers inherit it
    states = [...]  # StabilityPlasmaState objects
    with ProcessPoolExecutor(4, mp_context=get_context("spawn"), initializer=start_worker) as pool:
        results = list(pool.map(run, states))
```

- Put this code in a script file. `spawn` imports the script again in each worker, so the main guard
  is necessary. Julia is not safe across `fork`.
- Measured on 8 cores with 8 TokaMaker states: 4 workers need 116 s, 1 worker 215 s. With 4 workers,
  the load takes 72 s per worker (60 s with 1) and a run 22 s (19 s with 1). Each worker uses 3.1 to
  3.5 GB of memory. 1 and 4 workers give the same digits.
- More BLAS threads do not make a run faster. They change the results by less than 1e-10 (relative).
- Workers can call `load_gpec` at the same moment. In a new virtual environment, one of them resolves
  the Julia project (about 10 minutes) and the others wait for it.
- If a run fails, `pool.map` raises its `GPECRunError` and the other results are lost. To keep them,
  catch `GPECRunError` in `run` and return it.
- `load_eped_model` (EPED1) is not safe for starts at the same moment: it writes the file
  `juliapkg.json` of the Julia project at each load. If processes load EPED1, start them one after
  another: start a process when the load in the one before it is complete.

## Reference values

GPEC `v2.0.1-137-gd2b960296`, Julia 1.11.9, n = 1, default settings, no wall unless stated.

| Case | beta_N limit | Bracket (beta_N) | Earlier value |
|---|---|---|---|
| NSFsim DIII-D family (`examples/DIIID/`) | 2.8919 | 2.8747 – 2.9312 | — |
| TokaMaker 147131 family (`examples/DIIID/`) | 2.3253 | 2.3129 – 2.4922 | 2.3253 (PR #5, GPEC `f3dac441`) |
| TokaMaker 147131, `GPEC_TokaMaker_example.py`, no wall | 2.3253 | 2.3129 – 2.4922 | 2.34 (PR #2 notebook) |
| same, ideal conformal wall, standoff 0.5 | 3.6102 | 3.4696 – 3.7783 | 3.45 (PR #2 notebook) |

- With the fine and core settings, the two family limits change by less than 0.2 %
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

Tearing values of the 2/1 surface (the NSFsim values are integration references at rel 1e-6;
the TokaMaker values are at pressure fraction 1.00 of `GPEC_TokaMaker_example.py`):

| Case | Delta' (psi_N) | Delta' (r_s) | Delta_crit | Delta_eff | PR #2 notebook: Delta', Delta_crit |
|---|---|---|---|---|---|
| NSFsim history step 7, no wall | 56.30 | 49.91 | 57.76 | -7.84 | — |
| same, ideal conformal wall | 32.34 | 28.67 | 57.76 | -29.09 | — |
| TokaMaker 147131, no wall | 9.68 | 8.02 | 19.92 | -11.90 | 10.16, 19.93 |
| same, ideal conformal wall | 6.11 | 5.06 | 19.92 | -14.86 | 6.42, 19.93 |

- The other surfaces of NSFsim history step 7, and step 13, are in `tests/test_gpec_integration.py`
  (`TEARING`).
- At the stable points of the two TokaMaker scans, Delta' differs from the notebook by up to 5 %
  (7 % at fraction 1.46, next to the no-wall limit); Delta_crit agrees to about 0.01. The
  notebook used a g-file with F in single precision, a fixed grid of 257 points and another GPEC
  version.
- The prepared TokaMaker g-files have FPOL in single precision. This puts noise on the tearing index
  Delta' (its effect on delta_W was not measured). GPEC warns about it only when it reads the g-file
  itself, thus not in this interface. The example takes F from TokaMaker in memory, in double precision.

## Not in this interface

- Kinetic effects on the ideal stability.
- Tearing growth rates and real frequencies, toroidal inner-layer models (GGJ) and coupled
  rational surfaces.
- Neoclassical tearing modes.
- A chi_perp profile: `GPECConfig.chi_perp` is one value for all surfaces.
- A wall from a machine contour (GPEC reads a wall contour only from a file).
- A root search for the beta limit. The examples use fixed scans.
