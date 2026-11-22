# plasma-limits

Python library for computing tokamak plasma density limits for advanced scenario development.

## Installation

Requires Python ≥ 3.11. Install with [uv](https://docs.astral.sh/uv/):

```bash
uv sync
uv pip install -e .
```

## Usage

### Density limit
See [examples/density_limit_example.py](examples/density_limit_example.py) for a full example
that creates `PlasmaState` inside time loop and calculates Greenwald fraction and DL26 instability
metric over time.

DL26 limit is based on Andrew D. Maris's PhD thesis "Prediction and control of the tokamak density limit", 2026.


### Ideal MHD stability

See [GPEC setup, inputs and model limits](docs/gpec.md). The GPEC submodule is in
`dependencies/GPEC`; wrappers are in `src/plasma_limits/mhd_stability`.

- [One DIII-D state from toolkit history](examples/GPEC_DIIID_history_example.py):
  stable/unstable/inconclusive for a selected n and wall, without a pressure scan.
- [Prepared DIII-D beta scans](examples/GPEC_DIIID_beta_scan_example.py):
  TokaMaker and NSFsim equilibrium sets through the same interface.

The analysis does not require either equilibrium producer, OFT, or a Python-Julia
bridge. Input arrays and results pass through memory; file output is optional.

The density-limit import is now `plasma_limits.density_limit`, matching the
package layout used by the pedestal interface proposal.
