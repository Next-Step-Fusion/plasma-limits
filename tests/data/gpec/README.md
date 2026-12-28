# GPEC test data

Copied byte for byte from PR #5 (`codex/gpec-prepared-diiid`, commit `620b0c4b`, Ekaterina Matveeva),
`tests/data/gpec/`. Source of the equilibria: NSFsim `d3d_basic` prescribed-kinetics scan of DIII-D
(not EFIT #147131). The scan scales the deuteron and triton densities at fixed temperature profiles,
with a fixed total plasma current.

| File | Content | Multiplier | Producer β_N | PR #5 verdict (n=1, no wall) |
|---|---|---|---|---|
| `simulation_history.h5` | NSFsim history, 2 time steps: step 0 = case_08, step 1 = case_09 ("sliced without resampling from dense_scan/history.h5") | | | |
| `case_08.geqdsk` | g-file of case_08 | 2.15 | 2.1791 | stable |
| `case_09.geqdsk` | g-file of case_09 | 2.20 | 2.2329 | unstable (free-boundary mode) |
| `case_14.geqdsk` | g-file of case_14 | 2.45 | 2.5036 | unstable (fixed-boundary mode, internal crossings) |

sha256 (checked by `tests/test_reference_data.py`):

```
8e3bfe2dc60401dd06205d6d450051c0fcb2e9e7a37b0f449a04d745ad9b1729  simulation_history.h5
68ceafa5a94100fefc489845dacd95ed9edc22bdaa719c64657050898d5cc68b  case_08.geqdsk
a00671036346c9ee96c32bd355b5fcdd29371bfab01f0cff28c9063bb8729d12  case_09.geqdsk
9459d7974032c928a81d62629174471a9dc6df0df5a9301a2312ac44b62e538a  case_14.geqdsk
```
