"""In-memory GPEC interface using a reusable Julia worker and OS pipes."""

import json
import math
import os
import subprocess
import threading
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .equilibrium import EquilibriumState

MODULE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class GPECConfig:
    """Ideal stability settings; wall is 'none' or 'ideal_conformal'.

    standoff_fraction is the wall distance in units of plasma minor radius.
    qlow is an axis-side cutoff policy, not a guarantee about the excluded core.
    The fine/core/riccati presets reproduce the prepared-scan numerical checks.
    """

    n: int = 1
    wall: str = "none"
    standoff_fraction: float = 0.5
    preset: str = "baseline"
    qlow: float = 1.02

    def __post_init__(self):
        if not isinstance(self.n, int) or isinstance(self.n, bool) or self.n < 1:
            raise ValueError("n must be a positive integer")
        if self.wall not in ("none", "ideal_conformal"):
            raise ValueError(
                "Supported walls: none, ideal_conformal; RWM is not modeled"
            )
        if not math.isfinite(self.standoff_fraction) or self.standoff_fraction <= 0:
            raise ValueError("standoff_fraction must be positive and finite")
        if not math.isfinite(self.qlow) or self.qlow < 0:
            raise ValueError("qlow must be nonnegative and finite")
        if self.preset not in ("baseline", "fine", "core", "riccati"):
            raise ValueError("Unknown numerical preset")

    def solver_settings(self):
        fine = self.preset != "baseline"
        riccati = self.preset == "riccati"
        return {
            "equilibrium": {
                "eq_type": "efit",
                "eq_filename": "",
                "jac_type": "hamada",
                "grid_type": "auto",
                "mpsi": 0,
                "psilow": 1e-5 if self.preset == "core" else 1e-4,
                "psihigh": 0.995,
                "psi_accuracy": 0.00025 if fine else 0.001,
                "mtheta": 1028 if fine else 514,
                "flux_surface_rtol": 1e-10,
            },
            "force_balance": {
                "nn": self.n,
                "vac_flag": True,
                "frobenius_psi_max": 0.0,
                "qlow": self.qlow,
                "qhigh": 1e3,
                "truncate_at_rational_offset": True,
                "rational_offset_fraction": 0.2,
                "delta_mlow": 12 if fine else 8,
                "delta_mhigh": 12 if fine else 8,
                "mtheta_vacuum": 960,
                "singfac_min": 1e-4 if riccati else 1e-6,
            },
            "algorithm": "Riccati" if riccati else "Forward",
            "integration": {
                "eulerlagrange_tolerance": 1e-10,
                "save_interval": 1,
                "renorm_threshold": 1e3,
            },
            "wall": self.wall,
            "standoff_fraction": self.standoff_fraction,
        }


def classify_stability(diagnostics):
    """Classify ideal stability only after numerical and internal-mode checks."""
    finite = (
        "delta_w",
        "delta_w_imag",
        "beta_n",
        "plasma_asymmetry",
        "vacuum_asymmetry",
        "imaginary_energy_fraction",
    )
    if any(
        diagnostics.get(name) is None or not math.isfinite(diagnostics[name])
        for name in finite
    ):
        return "inconclusive"
    if any(
        diagnostics[name] >= 1e-3
        for name in (
            "plasma_asymmetry",
            "vacuum_asymmetry",
            "imaginary_energy_fraction",
        )
    ):
        return "inconclusive"
    crossings = diagnostics.get("internal_crossings", -1)
    if crossings < 0:
        return "inconclusive"
    if crossings > 0 or diagnostics["delta_w"] < -1e-8:
        return "unstable"
    if diagnostics["delta_w"] <= 1e-8:
        return "inconclusive"
    return "stable"


@dataclass(frozen=True)
class StabilityResult:
    """Conditional ideal stability and diagnostics, not a device beta limit.

    Stable means no detected ideal instability for the requested n, wall and
    retained flux domain. Warning messages remain visible even when screening
    passes. This object does not claim convergence or tearing-mode stability.
    """

    stability: str
    diagnostics: dict
    settings: dict
    provenance: dict
    warnings: tuple[str, ...]

    def as_dict(self):
        return asdict(self)


class GPECError(RuntimeError):
    """Solver or worker failure; no stability verdict is available."""


class GPECSession:
    """Load GPEC once and evaluate multiple array states sequentially.

    Inputs and results travel as JSON through pipes; no temporary equilibrium,
    TOML, or GPEC HDF5 files are created. Julia's package/compiler caches remain
    normal installation artifacts. Use as a context manager to close the worker.
    A session must not be shared by concurrent callers.
    """

    def __init__(self, *, julia="julia", threads=2):
        self._process = None
        self._log = []
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", JULIA_LOAD_PATH="@:@stdlib")
        try:
            self._process = subprocess.Popen(
                [
                    julia,
                    "--startup-file=no",
                    f"--project={MODULE / 'environment'}",
                    f"--threads={threads}",
                    str(MODULE / "worker.jl"),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                env=env,
            )
            self._reader = threading.Thread(target=self._read_log, daemon=True)
            self._reader.start()
            message = self._receive()
            if message.get("status") != "ready":
                raise GPECError(f"Worker initialization failed: {message}")
            self.provenance = message["provenance"]
        except BaseException:
            self.close()
            raise

    def _read_log(self):
        for line in self._process.stderr:
            self._log.append(line.rstrip())
            if len(self._log) > 1000:
                del self._log[:500]

    def _receive(self):
        line = self._process.stdout.readline()
        if not line:
            self._reader.join(timeout=2)
            raise GPECError("Julia worker stopped:\n" + "\n".join(self._log[-30:]))
        try:
            return json.loads(line)
        except ValueError as error:
            raise GPECError(f"Invalid Julia response: {line[:300]}") from error

    def run(self, state: EquilibriumState, config=None):
        if not isinstance(state, EquilibriumState):
            raise TypeError("state must be an EquilibriumState")
        config = GPECConfig() if config is None else config
        if not isinstance(config, GPECConfig):
            raise TypeError("config must be a GPECConfig")
        if self._process is None or self._process.poll() is not None:
            raise GPECError("Session is closed")
        request = {"state": state.as_payload(), "settings": config.solver_settings()}
        try:
            self._process.stdin.write(json.dumps(request, allow_nan=False) + "\n")
            self._process.stdin.flush()
            response = self._receive()
        except (BrokenPipeError, OSError) as error:
            raise GPECError("Julia worker communication failed") from error
        if response["status"] != "completed":
            raise GPECError(response.get("error", "GPEC solve failed"))
        diagnostics = response["diagnostics"]
        messages = list(response["warnings"])
        if config.preset == "riccati" and np.all(
            np.abs(state.F.astype(np.float32).astype(float) - state.F)
            <= 1e-8 * np.abs(state.F)
        ):
            messages.append(
                "FPOL values are consistent with single precision; converged tearing indices require separate precision checks."
            )
        return StabilityResult(
            classify_stability(diagnostics),
            diagnostics,
            asdict(config),
            dict(self.provenance),
            tuple(messages),
        )

    def close(self):
        process = self._process
        if process is None:
            return
        if process.poll() is None:
            process.stdin.close()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        if hasattr(self, "_reader"):
            self._reader.join(timeout=2)
        for stream in (process.stdin, process.stdout, process.stderr):
            stream.close()
        self._process = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
