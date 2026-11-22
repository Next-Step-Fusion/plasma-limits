# DIII-D stability with GPEC

`plasma_limits.mhd_stability` evaluates one existing equilibrium and returns ideal
stability diagnostics. The prepared beta scans use the same interface. TokaMaker/OFT
and NSFsim are equilibrium producers, not runtime dependencies. No Python-Julia bridge
or legacy Fortran GPEC build is needed.

## Install

Requirements: Git, Python >=3.11 and Julia 1.11 or 1.12. Clone the source branch of
this stacked PR; the target branch does not contain it until merged.

```bash
git clone --recurse-submodules --branch <source-branch> <repository-url>
cd plasma-limits
uv sync --extra mhd
bash scripts/setup_gpec.sh
```

For an existing checkout, run `git submodule update --init --recursive` first.
Without uv, use a virtual environment and `python -m pip install -e '.[mhd]'`.
The optional `mhd` dependencies are h5py and freeqdsk. Importing other modules
does not start Julia or require those readers. An editable source checkout with
the submodule is currently required; a standalone wheel is not a complete solver install.

GPEC is pinned at `f3dac441acc95b88a32461c7e3ed9a1a3a131d09`, a develop commit after
v2.0.1 (`v2.0.1-33-gf3dac441`). The interface verifies its source path, commit and
tracked-file cleanliness. Do not use `git submodule update --remote`.

One Julia worker is loaded per session. Inputs and results travel through OS pipes;
no intermediate EQDSK, TOML or GPEC HDF5 files are written. Julia's installation and
compiler caches are still used. Arrays are serialized, not shared zero-copy memory.
A session is sequential; concurrent callers must use separate sessions.

## One history state

```bash
uv run --extra mhd python examples/GPEC_DIIID_history_example.py --step 0
uv run --extra mhd python examples/GPEC_DIIID_history_example.py --step 1
uv run --extra mhd python examples/GPEC_DIIID_history_example.py --step 1 --wall ideal_conformal
```

Supply your own `simulation_history.h5` as the positional argument. `--step` is a
time index; -1 selects the last state. Each invocation solves one equilibrium,
without a pressure scan, and prints a result without saving files.

The bundled `tests/data/gpec/simulation_history.h5` contains actual NSFsim DIII-D
states at source indices 800 and 900 (0.08 and 0.09 s), corresponding to prepared
cases 08 and 09. All state datasets are preserved for those slices; device, setup
and control history are omitted. This is an analysis fixture, not a complete
toolkit restart archive. Source and fixture hashes are in `history_provenance.json`.

```python
from plasma_limits.mhd_stability import GPECConfig, GPECSession
from plasma_limits.mhd_stability.history_io import read_history

state = read_history("simulation_history.h5", step=-1)
with GPECSession() as solver:
    no_wall = solver.run(state)
    ideal_wall = solver.run(state, GPECConfig(wall="ideal_conformal"))
print(no_wall.stability, no_wall.diagnostics["delta_w"])
```

Applications can construct `EquilibriumState` directly from arrays. R and Z are in
metres, psi has shape (nR,nZ) in Wb/rad, F is in T m, pressure in Pa, q dimensionless,
and Ip is signed amperes. Profiles share normalized poloidal flux from 0 to 1.
The reader divides NSFsim flux by 2*pi, retains its (R,Z) ordering and uses exported
profiles on `eqdsk_data_psix_out`, not the kinetic rho_tor grid. It uses
`psi_separatrix`, not the interior `psi_boundary`. Ip comes from index 10 of
`eqdsk_plasma_equilibrium_data`, matching the toolkit's EQDSK export convention;
the raw `plasma_current` field can have the opposite sign. Missing fields are rejected.

## Meaning and limits of the result

`StabilityResult` contains a stability verdict, diagnostics, settings, GPEC/Julia
provenance and warnings. Diagnostics include beta_N, minimum delta_W, internal
crossings, numerical symmetry checks and actual integration limits. beta_N is
normalized beta, not ordinary beta in percent; delta_W has GPEC's eigenmode
normalization, not joules or growth-rate units.

- Negative delta_W indicates an ideal instability in the retained domain.
- Internal instability gives an unstable verdict even with positive free-boundary energy.
- Failed/nonfinite numerical checks, missing internal diagnostics, or near-zero
  energy give `inconclusive`. Solver failures raise `GPECError`.
- `stable` is conditional on n, wall and retained domain; it is not an all-mode
  certificate, a tearing verdict or a convergence claim. Warnings remain visible.

Defaults retain the prepared example's Forward integration, adaptive radial grid,
psi_accuracy=0.001, mtheta=514, eight sidebands, psilow=1e-4, psihigh=0.995,
qlow=1.02 and rational_offset_fraction=0.2. The axis-side qlow policy can exclude
additional core, and the rational-surface offset excludes edge plasma. Neither
excluded region is certified stable. The returned start/end describe the actual
domain. Ideal-only analysis needs no rotation or kinetic-layer assumptions.

`wall="none"` has no conducting wall. `wall="ideal_conformal"` is perfectly
conducting, offset from the computed plasma surface by 0.5 minor radii, as in
Adriana's update. `standoff_fraction` is configurable. This is a model wall, not
a measured DIII-D vessel contour. Finite wall resistivity and RWM are not modeled.

## Prepared beta scans

```bash
uv run --extra mhd python examples/GPEC_DIIID_beta_scan_example.py --output outputs/diiid --strict
uv run --extra mhd python tests/check_gpec_reference.py outputs/diiid
```

Without `--output`, the results stay in memory and the summary is printed. With
it, the example explicitly saves results.json, summary.json, runtime.json and
beta_limits.png. No per-point solver files are written. Use a fresh directory.
`--dataset tokamaker` or `--dataset nsfsim` selects one family.

Eight TokaMaker equilibria represent shot 147131 at 2300 ms, targeting the original
current/contour with a baseline jphi-linterp prescription. Fourteen NSFsim equilibria
represent generic d3d_basic, fixing total current and boundary mode while the
current-profile shape evolves. Both increase density at fixed temperature. These
are different equilibrium families, not a matched-shot solver benchmark.

Each pressure point has already been solved for force balance. A new beta scan
needs a producer to supply such a family; changing pressure in one g-file alone
is insufficient. A single state cannot determine a beta limit. Input manifests
preserve hashes/provenance. Kinetics CSVs are retained for future tearing work and
are unused by the ideal scan.

After 22 baseline solves, the first screened positive-to-negative bracket in each
dataset is repeated with three presets (34 solves when both brackets exist):

| Preset | Difference from baseline |
|---|---|
| fine | psi_accuracy=0.00025, mtheta=1028, twelve sidebands |
| core | fine settings with psilow=1e-5 |
| riccati | fine settings, Riccati, singular crossing distance 1e-4 instead of 1e-6 |

The summary requires complete unique coverage, no solver failures, screened bracket
endpoints and <=1% spread across interpolated estimates. Internal instabilities
above the first threshold cannot be interpreted as re-stabilization. Interpolation
does not solve another equilibrium or bound input-grid error. Some TokaMaker
W-inverse warnings persist and are retained in results.

The original pinned no-wall references are:

| Dataset | Solved beta_N bracket | Linear zero | Setting spread |
|---|---|---:|---:|
| TokaMaker | 2.312921–2.492243 | 2.325320 | 0.438% |
| NSFsim | 2.240710–2.296981 | 2.255849 | 0.189% |

`--wall ideal_conformal` analyzes the same family with a wall, but this pressure
range may not reach its ideal-wall limit. No bracket means no limit found in the
supplied range. No-wall references must not be applied to an ideal-wall scan.

## Updated notebook, versions and tearing

Adriana's November 20 update (6c0257d) is included: a conformal ideal wall at 0.5a
and v2 interfaces. Its documented GPEC test commit is **4f54bd2e9, after v2.0.1**,
with reported Julia 1.12.6 and OFT 26.9. This integration keeps its already-tested
f3dac441 pin to separate restructuring from a kernel upgrade. The notebook's fixed
257-point radial grid also differs from the adaptive grid here; its thresholds
are not a bit-for-bit reference for these scans. OFT is needed for notebook
equilibrium generation, not for analyzing supplied arrays or g-files.

Turco et al., [APS DPP 2013, YP8.22](https://meetings-archive.aps.org/dpp/2013/yp8/22),
report a sharp increase in classical Delta-prime near 90% of the corresponding
ideal stability limit in several DIII-D scenarios. This supports flagging
beta/beta_limit >=0.9 as highly sensitive, not a universal validity theorem.
Below 0.9, numerical/profile checks are still required. The reference limit must
use the same equilibrium family, n, wall and core/edge treatment. The ideal scan
must still approach/cross its zero: the 0.9 caution applies to tearing interpretation,
not to truncating the ideal calculation. TokaMaker's single-precision FPOL exports
add a separate Delta-prime uncertainty.

This interface returns ideal diagnostics only. It does not compute Delta-prime or
Delta_crit, infer tearing stability, or validate all generation/tearing notebook
calls. Complete tearing/profile validation, RWM, a matched NSFsim reconstruction
of shot 147131 and kernel-version comparisons remain separate work.

## Tests and repository structure

```bash
uv run --extra mhd python -m unittest discover -s tests -p 'test_*.py' -v
RUN_GPEC_INTEGRATION=1 uv run --extra mhd python -m unittest discover -s tests -p 'test_gpec_integration.py' -v
```

Real integration tests compare history states with independent toolkit g-file
exports, exercise both wall conditions and an internally unstable state, and
check for unwanted solver files. Linux CI targets Julia 1.11 and 1.12; its status
must be reviewed before merging.

The history/export comparison allows 0.1% relative difference in delta_W and
1e-5 in beta_N, q0 and domain limits (absolute tolerance 1e-5). This accounts for
the observed amplification of g-file rounding near the threshold; it is not an
uncertainty bound on the physics prediction.

Solver code is in dependencies/, wrappers in src/plasma_limits/, short entry
points in examples/, and tests/data/reference results in tests/. Two Julia TOMLs
declare and lock dependencies; two input TOMLs describe the scans. Presets are
configuration objects, without duplicated decks, dependency-path TOML or per-point
TOML output. The upstream GPEC kernel is unchanged. Its regression harness remains
an additional requirement for a kernel upgrade; this restructuring makes none.
