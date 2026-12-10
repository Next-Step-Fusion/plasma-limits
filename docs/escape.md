# Pedestal prediction with ESCAPE

`plasma_limits.pedestal_prediction.ESCAPE_interface` runs ESCAPE (EPED Saarelma-Connor Adapted
Pedestal Evolution) for one plasma and returns the predicted pedestal. The README tells how to
install and use it. This page tells what the result means, which settings it depends on, and which
reference values the ARC example gives.

## What one run does

ESCAPE iterates two models until the pedestal stops changing:

1. The Saarelma-Connor model [1] calculates the electron density ne in the pedestal, with the
   neutral densities (Franck-Condon and charge-exchange), from the current Te profile. The core ne
   is shifted to join the new pedestal.
2. EPED (EPED1 or EPED_SPARC, neural networks) calculates the pedestal pressure, the pedestal
   width and beta_N from the geometry, Ip, B and the ne at the pedestal top.
3. ESCAPE puts a tanh Te pedestal with the EPED height and width into the Te profile, and the
   next iteration starts.

The equilibrium (psi, F, q, boundary) is not solved again: it stays as given in
`PedestalPlasmaState`. ESCAPE sets Ti = T_rat · Te and ni = ne.

## Meaning of the result

- `ESCAPEResult.history` has one `IterationRecord` for each iteration. `ESCAPEResult.final` is the
  last one: `pedestal_height` (EPED pedestal pressure, MPa), `pedestal_width` (psi_N), `psi_ped`
  (pedestal top, psi_N), `Te_ped_eV`, `ne_ped`, `betan`, and the ne and Te profiles.
- `loop_tol` is the relative change of the pedestal height plus that of the width, from the
  previous iteration. `converged` is True if the run stopped because `loop_tol` < `tol` (default
  1e-5), before `max_iter` (default 500).
- A result with `converged=False` is the state after `max_iter` iterations, not a prediction.
  Look at `loop_tol` of the last records.
- ESCAPE gets Te_ped from p_ped = (1 + T_rat) · ne · Te_ped. Thus with Z_eff > 1 it ignores the
  dilution (ni < ne).
- EPED is a neural-network fit. Outside its training range, EPEDNN prints a warning, and the
  result is an extrapolation.
- ESCAPE physically targets ELMy H-mode plasmas. For negative triangularity, EPED (and thus
  ESCAPE) gives unphysical results. The CENTAUR example shows only the data flow.

## Settings

- Model: `SCConfig(model="1D")` (default, scipy) or `model="3D"` (needs Firedrake). The 3D model
  has more neutral settings, for example the charge-exchange neutrals (`ncx_x0_ratio`); see the
  `SCConfig` docstring.
- Free parameters (`FreeParams`, default ARC values): `alpha_crit` 0.01, `C_KBM` 0.3,
  `De_chie_etg` 0.1, `nFC_x0` 1e15 m^-3, `ncx_x0_ratio` 15. The result depends on them. For
  another machine, choose them for that machine.
- Boundary conditions of the ne solve (`PedestalPlasmaState`): `psi_N_inner_boundary` (default
  0.85), `ne_sep`, and one ne gradient. ESCAPE keeps them for the whole run. In a coupled run, a
  scrape-off layer code gives the separatrix values and a transport solver the inner values.
- `EPEDConfig(name="EPED1")` (Julia, default) or `"EPED_SPARC"` (TensorFlow). With
  `pres_gfile=True`, EPED uses `PedestalPlasmaState.pressure` instead of the pressure from the
  kinetic profiles.

## Reference values

ARC (g-file and profile files of ESCAPE's ARC example), ESCAPE `bab3803ff` (the submodule pin), EPED1, default
`SCConfig` and `FreeParams`, 5 iterations (`tests/data/arc_1d_baseline.npy`,
`arc_3d_baseline.npy`):

| Model | pedestal_height [MPa] | pedestal_width [psi_N] | psi_ped | Te_ped [eV] | loop_tol, iteration 5 |
|---|---|---|---|---|---|
| 1D, scipy | 0.0848 | 0.0280 | 0.9720 | 2491 | 6.1e-3 |
| 3D, Firedrake | 0.0973 | 0.0320 | 0.9680 | 2702 | 1.5e-2 |

- The runs are not converged at `tol=1e-5` after 5 iterations: the values are a test baseline,
  not a converged ARC prediction.
- The integration tests compare the 1D run bit for bit, and the 3D run to a relative tolerance of
  1e-10 (PyOP2 compiles for the local CPU).
- After 5 iterations, the 3D model gives a pedestal height 15 % higher than the 1D model for the
  same input.

## Not in this interface

- Files: the interface writes no files. Only with `model="3D"`, `implementation="firedrake"`
  and `SCConfig(verbose=True)` does ESCAPE save one PNG per iteration.
- The EPED_SCOPING model (ESCAPE does not calculate its inputs).
- A time-dependent coupling. A time loop is a user loop over `run_escape`.

[1] Saarelma-Connor pedestal density model: https://doi.org/10.1088/1741-4326/ad4b3e
