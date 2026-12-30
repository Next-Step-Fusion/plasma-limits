# Prepared DIII-D equilibrium families

| Family | Points | Source | Scan |
|---|---|---|---|
| `nsfsim` | 14 | NSFsim `d3d_basic`, free boundary with iso-flux shape control (not EFIT #147131) | D and T densities scaled at fixed temperature profiles, fixed total plasma current |
| `tokamaker` | 8 | TokaMaker reconstruction of EFIT #147131 at 2300 ms | thermal pressure scaled through the electron and ion densities, temperature and rotation unchanged |

Layout:

```
inputs/<family>.toml                          manifest of the family
inputs/nsfsim/simulation_history.h5           NSFsim history, one time step per scan point
inputs/tokamaker/case_NN/equilibrium.geqdsk   g-file of one scan point
inputs/tokamaker/case_NN/kinetics.csv         kinetic profiles of the point
inputs/tokamaker/generation_manifest.json     how the TokaMaker family was made
```

A manifest gives the family's `device`, `source`, `constraints` and `scan`, and per point, in scan
order: `id`, `multiplier` (the scan variable) and `producer_beta_n` (β_N of the code that made the
equilibrium). Paths are relative to this folder. `tests/test_reference_data.py` checks the sha256
values.

- `nsfsim.toml` gives the path and the `sha256` of the history, how it was made (`generator`,
  `recipe`) and, per point, the history `step` and two quality values. The history also holds the
  kinetic profiles. All profiles end at NSFsim's boundary (`psi_boundary`), the surface at psi_N 0.995
  of the separatrix, but the last value of `psi_profile` is `psi_separatrix`; see `history_state` in
  `GPEC_DIIID_history_example.py`.
- `tokamaker.toml` gives, per point, the `equilibrium` and `kinetics` paths and the `sha256` of the
  g-file. The examples use the g-files only. The family is copied byte for byte from PR #5
  (`codex/gpec-prepared-diiid`, commit `620b0c4b`, Ekaterina Matveeva), `tests/data/gpec/inputs/`.

The GPEC tests use the same files.

## TokaMaker inputs of 147131 at 2300 ms

`tokamaker_147131/` holds the inputs of the PR #2 notebook (`examples/GPEC_Coupling/`, commit `6c0257d`,
Adriana Ghiozzi), copied byte for byte: `g147131.02300_DIIID_KEFIT` (kinetic EFIT g-file),
`g147131.02300_DIIID_KEFIT_corrected.kin` (n_e, n_i, T_e, T_i, ω_E×B against ψ_N) and `DIIID_mesh.h5`
(the DIII-D TokaMaker mesh of the OFT DIII-D baseline example). `GPEC_TokaMaker_example.py` uses them;
it needs TokaMaker, which is not a dependency of plasma-limits.
