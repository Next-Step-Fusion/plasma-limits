# Prepared DIII-D equilibrium families

Copied byte for byte from PR #5 (`codex/gpec-prepared-diiid`, commit `620b0c4b`, Ekaterina Matveeva),
`tests/data/gpec/inputs/` and `tests/data/gpec/.gitattributes`. The NSFsim history and `manifest.toml`
in `inputs/nsfsim/` are not from PR #5.

| Family | Points | Source | Scan |
|---|---|---|---|
| `nsfsim` | 14 | NSFsim `d3d_basic` prescribed-kinetics scan (not EFIT #147131) | D and T densities scaled at fixed temperature profiles, fixed total plasma current |
| `tokamaker` | 8 | TokaMaker reconstruction of EFIT #147131 at 2300 ms | thermal pressure scaled through the electron and ion densities, temperature and rotation unchanged |

Layout:

```
inputs/<family>.toml                          manifest of the family
inputs/<family>/case_NN/equilibrium.geqdsk    g-file of one scan point
inputs/<family>/case_NN/kinetics.csv          kinetic profiles of the point
inputs/nsfsim/generation_report.json          how the NSFsim family was made
inputs/tokamaker/generation_manifest.json     how the TokaMaker family was made
```

A manifest gives the family's `device`, `source`, `constraints` and `scan`, and per point, in scan
order: `id`, `multiplier` (the scan variable), the `equilibrium` and `kinetics` paths (relative to
this folder), `producer_beta_n` (β_N of the code that made the equilibrium) and the `sha256` of the
g-file. `tests/test_reference_data.py` checks the sha256 values.

The ideal MHD examples use the g-files only. The kinetic profiles are for tearing stability.

NSFsim case_08, case_09 and case_14 are also in `tests/data/gpec/` (the same bytes).

## NSFsim free-boundary beta scan

`inputs/nsfsim/simulation_history.h5` is a second NSFsim scan of 14 points, separate from the `nsfsim`
family above: free boundary with iso-flux shape control. `inputs/nsfsim/manifest.toml` gives the sources,
the recipe, the sha256 and, per point, the history `step`, the `multiplier` (density factor),
`producer_beta_n` (NSFsim β_N) and two quality values. `tests/test_reference_data.py` checks the sha256,
the multipliers and β_N.

## TokaMaker inputs of 147131 at 2300 ms

`tokamaker_147131/` holds the inputs of the PR #2 notebook (`examples/GPEC_Coupling/`, commit `6c0257d`,
Adriana Ghiozzi), copied byte for byte: `g147131.02300_DIIID_KEFIT` (kinetic EFIT g-file),
`g147131.02300_DIIID_KEFIT_corrected.kin` (n_e, n_i, T_e, T_i, ω_E×B against ψ_N) and `DIIID_mesh.h5`
(the DIII-D TokaMaker mesh of the OFT DIII-D baseline example). `GPEC_TokaMaker_example.py` uses them;
it needs TokaMaker, which is not a dependency of plasma-limits.
