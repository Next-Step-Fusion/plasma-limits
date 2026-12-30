# plasma-limits

Python library for computing tokamak plasma density limits for advanced scenario development.

## Installation

Requires Python ≥ 3.11. The package is `plasma_limits`, with the subpackages
`plasma_limits.density_limit`, `plasma_limits.pedestal_prediction` and
`plasma_limits.mhd_stability`. The installation below
gives all models: the density limit, and the pedestal prediction with ESCAPE (1D model, scipy)
and EPED1.

ESCAPE comes from the git submodule `dependencies/ESCAPE`. Get it first:

```bash
git submodule update --init --recursive dependencies/ESCAPE
```

The MHD stability interface (`plasma_limits.mhd_stability`) uses GPEC from
the git submodule `dependencies/GPEC`. plasma-limits must then be an editable install, because
it finds GPEC relative to its source files:

```bash
git submodule update --init dependencies/GPEC
```

### Development (this repository, with [uv](https://docs.astral.sh/uv/))

```bash
uv sync
```

`uv sync` installs plasma-limits and ESCAPE (from `dependencies/ESCAPE`) as editable packages.
Without the submodule, `uv sync` fails.

### In another Python environment

```bash
pip install -e "/path/to/plasma-limits/dependencies/ESCAPE[eped1]"
pip install /path/to/plasma-limits            # or: pip install -e /path/to/plasma-limits
```

ESCAPE must be an editable install, because it finds the `EPED_SPARC` model weights relative to
its source files. ESCAPE is not a dependency of the package: the PyPI package `escape` is an
unrelated project.

### Optional

- The 3D model and `implementation='firedrake'` need Firedrake.
- The `EPED_SPARC` model needs TensorFlow (`pip install tensorflow`). ESCAPE loads `epednn_mit`
  from `dependencies/ESCAPE/dependencies/epednn_mit/src`; you do not install it.

See the ESCAPE documentation for their installation.

## Usage

### Density limit

The density limit is based on dimensionless collisionality and pressure [1, 2].

See [examples/density_limit_example.py](examples/density_limit_example.py) for a full example
that creates `PlasmaState` inside time loop and calculates Greenwald fraction and DL26 instability
metric over time.

DL26 limit is based on Andrew D. Maris's PhD thesis "Prediction and control of the tokamak density limit", 2026.

### Pedestal prediction

`plasma_limits.pedestal_prediction.ESCAPE_interface` is an in-memory interface to ESCAPE
(EPED Saarelma-Connor Adapted Pedestal Evolution). ESCAPE couples the Saarelma-Connor pedestal
density model [3] with EPED neural networks (EPEDNN). It physically targets ELMy H-mode plasmas.
ESCAPE was created by John Anthony Labbate and Andrew Oak Nelson.

The interface reads and writes no files: you give all inputs as arrays, and you get the results
as objects. The only files that are read are the EPED model weights and the atomic-rate tables
that come with ESCAPE.

| Name | Purpose |
|---|---|
| `PedestalPlasmaState` | All physical inputs of one run: equilibrium, kinetic profiles, species, heating power |
| `SCConfig`, `FreeParams` | Saarelma-Connor solver settings and free parameters |
| `EPEDConfig`, `load_eped_model` | Select and load the EPED model (`EPED1` or `EPED_SPARC`) |
| `run_escape` | Run the ESCAPE loop for one plasma; returns an `ESCAPEResult` |
| `ESCAPEResult`, `IterationRecord` | Convergence flag and one record per iteration (profiles, pedestal height and width, neutrals) |
| `ESCAPERunError` | A failed run; it keeps the records made before the failure |

```python
from plasma_limits.pedestal_prediction.ESCAPE_interface import (
    PedestalPlasmaState, SCConfig, load_eped_model, run_escape)

state = PedestalPlasmaState(R=..., Z=..., psi=..., ...)  # see the docstring for fields and units
eped = load_eped_model()                                 # load once
result = run_escape(state, eped, SCConfig(), max_iter=5)
print(result.converged, result.final.pedestal_height, result.final.pedestal_width)
```

Notes:
- The default model is 1D with the scipy implementation. The 3D model and
  `implementation='firedrake'` need Firedrake; see the ESCAPE documentation for its installation.
- Load the EPED model once with `load_eped_model`, and give the same `EPEDModel` to each run of a
  scan or a time loop. Each call of `load_eped_model` loads the model again.
- On the first load of EPED1, juliapkg downloads Julia (if necessary) and EPEDNN.jl from GitHub.
  This needs network access.
- EPED1 runs in Julia, which is not safe across `fork`. For parallel runs, start the processes
  with `spawn` (`multiprocessing.get_context("spawn")`), one after another (see "Parallel jobs" in
  [docs/gpec.md](docs/gpec.md#parallel-jobs)).
- With the 3D model, `implementation='firedrake'` and `SCConfig(verbose=True)`, ESCAPE saves one
  diagnostic PNG per iteration to the working directory. With the default `verbose=False`, nothing
  is written.
- ESCAPE prints its progress to stdout on each iteration.
- See [docs/escape.md](docs/escape.md) for the meaning and the limits of the result, and for
  reference values.

Examples (each saves a plot of the profiles to `outputs/` in the working directory):
- [examples/ESCAPE_ARC_example.py](examples/ESCAPE_ARC_example.py): ARC, from the g-file and the
  profile files of ESCAPE's ARC example. Reads the g-file with `freeqdsk`.
- [examples/ESCAPE_CENTAUR_example.py](examples/ESCAPE_CENTAUR_example.py): CENTAUR, from an
  NSFsim history file (`examples/CENTAUR/centaur.h5`). CENTAUR has negative triangularity, for
  which ESCAPE gives unphysical results. This example only shows the data flow.

### MHD stability (ideal and tearing)

`plasma_limits.mhd_stability.GPEC_interface` is an in-memory interface to GPEC
(GeneralizedPerturbedEquilibrium.jl). For one equilibrium and one toroidal mode number n, GPEC
calculates the energy delta_W of the least stable free-boundary mode, without a wall or with an
ideal wall at a constant distance from the plasma (conformal wall). For each rational surface
q = m/n, it also gives the tearing stability index Delta'. When the state has kinetic profiles,
it also gives the Glasser threshold Delta_crit of GPEC's SLAYER layer model and
Delta_eff = Delta' - Delta_crit (both referenced to r_s). GPEC runs in the Python process through
juliacall. The interface reads and writes no files.

| Name | Purpose |
|---|---|
| `StabilityPlasmaState` | The equilibrium: psi(R, Z) [Wb/rad], psi at axis and boundary, Ip, and F, q, pressure on a uniform psi_N grid; optional kinetic profiles (ne, Te, Ti, omega_E, Z_eff) for Delta_crit |
| `GPECConfig` | n, wall, the numerical settings of GPEC, and the settings of the Delta_crit model |
| `load_gpec`, `GPECModel` | Load GPEC once |
| `run_gpec` | Run GPEC for one equilibrium; returns a `GPECResult` |
| `GPECResult` | Verdict (`stable`, `unstable`, `inconclusive`), delta_W, beta_N, crossings of the fixed-boundary criterion, dominant poloidal mode number, numerical checks, rational surfaces, warnings |
| `RationalSurface` | m, n, psi_N, q and r_s [m] of one rational surface, and its Delta', Delta_crit, Delta_eff |
| `GPECRunError` | A failed run; it keeps the GPEC warnings |
| `beta_limit`, `BetaLimit` | The first stable-to-unstable bracket of a scan and the beta_N at delta_W = 0 in it |

```python
from plasma_limits.mhd_stability.GPEC_interface import GPECConfig, StabilityPlasmaState, load_gpec, run_gpec

model = load_gpec()                                       # load once
state = StabilityPlasmaState(R=..., Z=..., psi=..., ...)  # see the docstring for fields and units
result = run_gpec(state, model, GPECConfig(wall="ideal_conformal"))
print(result.stability, result.delta_W, result.beta_N)
for surface in result.rational_surfaces:
    print(surface.m, surface.n, surface.delta_prime_rs, surface.delta_crit, surface.delta_eff)
print(result.surfaces(2, 1))                              # tuple of the 2/1 surfaces (two with reversed shear)
```

Notes:
- Load GPEC once with `load_gpec`, and give the same `GPECModel` to each run. The load takes
  about 1 minute, because it runs GPEC once so that Julia compiles the code.
- The first `load_gpec()` in a virtual environment adds GPEC to the Julia project of juliapkg and
  resolves it again. This takes about 10 minutes and needs network access. It must occur before
  Julia starts in the process (for example, before `load_eped_model`).
- GPEC needs Julia 1.11 or later. juliapkg selects the Julia version; with a Python whose OpenSSL
  is older than 3.5, it uses Julia 1.11.
- Import h5py before Julia starts (before `load_gpec` or `load_eped_model`). After Julia starts,
  h5py cannot load its HDF5 library.
- Julia is not safe across `fork`. For parallel runs, start the processes with `spawn`; see
  "Parallel jobs" in [docs/gpec.md](docs/gpec.md).
- `GPECResult.provenance` gives the GPEC revision. Local changes in `dependencies/GPEC` show as
  `-dirty`.
- A verdict is only for its n, wall and radial domain. Delta' has no meaning at an
  ideal-unstable point. See [docs/gpec.md](docs/gpec.md) for the meaning and the limits of the
  result, and for reference values.

Examples (no file is written):
- [examples/GPEC_DIIID_history_example.py](examples/GPEC_DIIID_history_example.py): DIII-D
  states from an NSFsim history file, without and with a wall, with the 2/1 tearing values.
- [examples/GPEC_DIIID_geqdsk_example.py](examples/GPEC_DIIID_geqdsk_example.py): DIII-D
  states from TokaMaker g-files.
- [examples/GPEC_DIIID_beta_scan_example.py](examples/GPEC_DIIID_beta_scan_example.py): the beta
  limit of the prepared DIII-D equilibrium families in `examples/DIIID/` (NSFsim and TokaMaker).
- [examples/GPEC_DIIID_resolution_check_example.py](examples/GPEC_DIIID_resolution_check_example.py):
  the same limits with finer GPEC settings.
- [examples/GPEC_TokaMaker_example.py](examples/GPEC_TokaMaker_example.py): pressure scans of
  DIII-D 147131 with TokaMaker, without and with a wall, in memory, with the 2/1 tearing values
  of the stable points. It needs TokaMaker
  (OpenFUSIONToolkit 26.9), which is in the optional dependency group `tokamaker`:
  `uv sync --group tokamaker`. An OpenFUSIONToolkit on `PYTHONPATH` comes before it.

### References

[1] Maris, A. D. et al. Correlation of the L-mode density limit with edge collisionality. Nucl. Fusion (2024) doi:10.1088/1741-4326/ad90f0.

[2] Maris, A. D. et al. Real-time avoidance of the L-mode and H-mode density limit via machine-learned stability metrics. Nucl. Fusion 66, 056002 (2026).

[3] Saarelma-Connor pedestal density model: https://doi.org/10.1088/1741-4326/ad4b3e
