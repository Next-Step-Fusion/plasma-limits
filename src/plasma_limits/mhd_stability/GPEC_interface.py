"""In-memory interface to GPEC (GeneralizedPerturbedEquilibrium.jl) for ideal MHD and tearing stability.

GPEC is a Julia package. This module calls it in-process through juliacall:
the caller gives the equilibrium as arrays, and results are returned in
memory. No file is written.

GPEC is loaded lazily, on first use, so importing this module needs only the
standard library and numpy.

GPEC comes from the git submodule ``dependencies/GPEC``. ``GPEC_ROOT`` is that
checkout, or None if it is not there. plasma-limits must be an editable install
from a clone, because GPEC is found relative to this file.
"""
import math
import dataclasses
import subprocess
import sys
from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path

import numpy as np

from plasma_limits._common import _GRID_ATOL, _check_uniform_grid, _field_values, _rebuild

__all__ = ["StabilityPlasmaState", "GPECConfig", "GPECModel", "load_gpec", "run_gpec", "GPECResult", "RationalSurface",
           "GPECRunError", "BetaLimit", "beta_limit"]


def _gpec_root():
    """dependencies/GPEC of the clone that plasma-limits is installed from, or None if it isn't checked out."""
    root = Path(__file__).resolve().parents[3] / "dependencies" / "GPEC"  # <root>/src/plasma_limits/mhd_stability/
    return root if (root / "Project.toml").is_file() else None


GPEC_ROOT = _gpec_root()

_ARRAY_FIELDS = ("R", "Z", "psi", "F", "q", "pressure")
_SCALAR_FIELDS = ("psi_axis", "psi_boundary", "Ip")
_KINETIC_PROFILES = ("ne", "Te", "Ti", "omega_E", "Z_eff")
_KINETIC_FIELDS = ("psi_N_kinetic",) + _KINETIC_PROFILES  # All arrays, all optional.
_MIN_POINTS = 4  # GPEC fits cubic splines to the grids and the profiles.
_MIN_PSI_SPAN = 1e-10  # GPEC's IMAS reader stops on a smaller |psi_boundary - psi_axis|.


@dataclass(frozen=True, eq=False, kw_only=True)
class StabilityPlasmaState:
    """The equilibrium of one GPEC run. All fields are keyword-only.

    The user fills in every field directly. The user is responsible for
    correct data and units. The state keeps float64, read-only copies of all
    arrays, so a later change to the caller's arrays has no effect on it.
    The equilibrium fields have the names and units of PedestalPlasmaState,
    so the same arrays fill both states. The constructor raises ValueError on shapes, grids and
    values that make GPEC crash or misread the input.

    Equilibrium grid:
        R (nr,), Z (nz,): uniform 1D grids [m].
        psi (nz, nr): poloidal flux on the (Z, R) grid [Wb/rad]
            (flux divided by 2*pi).
    Equilibrium scalars:
        psi_axis, psi_boundary: psi at the magnetic axis and at the LCFS [Wb/rad].
        Ip: plasma current [A], sign kept.
    Flux functions, on a uniform psi_N grid from 0 to 1 with len(F) points:
        F: R*B_phi [T m], in double precision. GPEC differentiates the
            spline of F, so F rounded to single precision puts noise of
            order +-2-3 on Delta' (GPEC's estimate at 257 radial nodes).
            G-files of older TokaMaker versions (save_eqdsk), for example
            examples/DIIID/inputs/tokamaker (OFT 26.6.dev26), have F in
            single precision; OFT 26.9 writes it in double precision.
            This is not checked.
        q: safety factor, with any sign. Required, but only for a check: GPEC
            computes its own q from psi and F. GPECResult.q0 and the psi_N
            and q of RationalSurface come from GPEC's q. If |q| differs from
            GPEC's q by more than 1 % at psi_N 0.05 to 0.90,
            GPECResult.warnings tells this; the other results do not change.
        pressure: plasma pressure [Pa].
    Kinetic profiles (optional, for the tearing threshold):
        With them, run_gpec also gives Delta_crit and Delta_eff of each
        rational surface (RationalSurface). Give all of them or none.
        GPEC uses psi_N as their radial coordinate.
        Delta_crit uses the values of ne, Te and Z_eff at each surface.
        GPEC's checks of its layer model also use the gradients of ne, Te
        and Ti, and can reject the profiles at a surface (see
        RationalSurface).
        Rotation does not enter Delta_crit or Delta_eff, with both models.
        omega_E is required, but only parts of GPEC that this interface does
        not call use it (for example, the tearing growth rates).
        psi_N_kinetic (n,): their psi_N grid. It increases strictly from 0
            to 1, with at least 4 points. It can be non-uniform.
        ne (n,): electron density [m^-3].
        Te, Ti (n,): electron and ion temperature [keV].
        omega_E (n,): E x B rotation frequency per unit n [rad/s], sign kept.
        Z_eff (n,): effective charge (a profile; a scalar in PedestalPlasmaState).
    """

    R: np.ndarray
    Z: np.ndarray
    psi: np.ndarray

    psi_axis: float
    psi_boundary: float
    Ip: float

    F: np.ndarray
    q: np.ndarray
    pressure: np.ndarray

    psi_N_kinetic: np.ndarray | None = None
    ne: np.ndarray | None = None
    Te: np.ndarray | None = None
    Ti: np.ndarray | None = None
    omega_E: np.ndarray | None = None
    Z_eff: np.ndarray | None = None

    def __post_init__(self):
        for name in _ARRAY_FIELDS + _KINETIC_FIELDS:
            if name in _KINETIC_FIELDS and getattr(self, name) is None:
                continue
            arr = np.array(getattr(self, name), dtype=np.float64)
            arr.flags.writeable = False
            object.__setattr__(self, name, arr)
        for name in _SCALAR_FIELDS:
            object.__setattr__(self, name, float(getattr(self, name)))
        self._validate()

    def __reduce__(self):
        return _rebuild, (type(self), _field_values(self))

    def _validate(self):
        """Raise ValueError on inputs that make GPEC crash or misread them without an error.

        Units are not checked. Of the physical values, only the kinetic profiles are checked.
        """
        missing = [name for name in _KINETIC_FIELDS if getattr(self, name) is None]
        if 0 < len(missing) < len(_KINETIC_FIELDS):
            raise ValueError(f"give all kinetic profiles or none, missing: {', '.join(missing)}")
        kinetic = () if missing else _KINETIC_FIELDS
        for name in _ARRAY_FIELDS + _SCALAR_FIELDS + kinetic:
            if not np.all(np.isfinite(getattr(self, name))):
                raise ValueError(f"{name} must be finite")
        for name in ("R", "Z"):
            _check_uniform_grid(name, getattr(self, name))
            if len(getattr(self, name)) < _MIN_POINTS:
                raise ValueError(f"{name} must have at least {_MIN_POINTS} points: GPEC fits cubic splines")
        if self.R[0] <= 0.0:
            raise ValueError(f"R must be positive, got R[0] = {self.R[0]!r}")
        if self.psi.shape != (len(self.Z), len(self.R)):
            raise ValueError(f"psi must have shape (len(Z), len(R)) = {(len(self.Z), len(self.R))}, "
                             f"got {self.psi.shape}")
        if self.F.ndim != 1 or len(self.F) < _MIN_POINTS:
            raise ValueError(f"F must be a 1D array with at least {_MIN_POINTS} points, got shape {self.F.shape}")
        for name in ("q", "pressure"):
            if getattr(self, name).shape != self.F.shape:
                raise ValueError(f"{name} must have the shape of F {self.F.shape}, got {getattr(self, name).shape}")
        if np.any(self.F == 0.0) or np.any(np.sign(self.F) != np.sign(self.F[-1])):
            raise ValueError("F must have one sign and no zero: GPEC uses |F| and the sign of F[-1]")
        if self.Ip == 0.0:
            raise ValueError("Ip must not be 0")
        span = abs(self.psi_boundary - self.psi_axis)
        if span < _MIN_PSI_SPAN:
            raise ValueError(f"|psi_boundary - psi_axis| must be at least {_MIN_PSI_SPAN} Wb/rad, got {span!r}")
        if kinetic:
            self._validate_kinetics()

    def _validate_kinetics(self):
        x = self.psi_N_kinetic
        if x.ndim != 1 or len(x) < _MIN_POINTS:
            raise ValueError(f"psi_N_kinetic must be a 1D array with at least {_MIN_POINTS} points, "
                             f"got shape {x.shape}")
        if not np.all(np.diff(x) > 0):
            raise ValueError("psi_N_kinetic must increase strictly")
        # The tolerance accepts ends with float32 rounding.
        if abs(x[0]) > _GRID_ATOL or abs(x[-1] - 1.0) > _GRID_ATOL:
            raise ValueError(f"psi_N_kinetic must go from 0 to 1, got {float(x[0])!r} to {float(x[-1])!r}")
        for name in _KINETIC_PROFILES:
            if getattr(self, name).shape != x.shape:
                raise ValueError(f"{name} must have the shape of psi_N_kinetic {x.shape}, "
                                 f"got {getattr(self, name).shape}")
        for name in ("ne", "Te", "Ti"):
            if np.any(getattr(self, name) <= 0.0):
                raise ValueError(f"{name} must be positive")
        if np.any(self.Z_eff < 1.0):
            raise ValueError("Z_eff must be at least 1")


def _gpec_inputs(state):
    """The arrays and values of the IMAS dd of GPEC_bridge.jl (make_dd), keyed by dd field name.

    GPEC's IMAS reader shifts and flips psi and takes |F| itself, so no sign is changed here.
    """
    return {"R": state.R, "Z": state.Z,
            "psi": state.psi.T,  # profiles_2d.psi is (R, Z)
            "psi_axis": state.psi_axis, "psi_boundary": state.psi_boundary, "ip": state.Ip,
            "psi_1d": np.linspace(state.psi_axis, state.psi_boundary, len(state.F)),  # exact end points
            "f": state.F, "pressure": state.pressure, "q": state.q}


def _kinetic_inputs(state):
    """The kinetic profiles of GPEC_bridge.jl (delta_crits) in GPEC's units, or None if the state has none."""
    if state.psi_N_kinetic is None:
        return None
    return {"psi": state.psi_N_kinetic, "n_e": state.ne,
            "T_e": state.Te * 1e3, "T_i": state.Ti * 1e3,  # keV to eV
            "omega_E": state.omega_E, "zeff": state.Z_eff}


_WALLS = ("none", "ideal_conformal")
_ALGORITHMS = ("Forward", "Riccati")
_DELTA_CRIT_MODELS = ("fitzpatrick", "toroidal")
_PSIHIGH = 0.995  # Outer end of the GPEC radial domain [psi_N].

# Fixed GPEC settings. imas_cocos=2: psi goes to GPEC in Wb/rad, without a 2*pi factor.
_EQUILIBRIUM_FIXED = {"imas_cocos": 2, "jac_type": "hamada", "grid_type": "auto", "mpsi": 0,
                      "psihigh": _PSIHIGH, "flux_surface_rtol": 1e-10}
_FORCE_BALANCE_FIXED = {"vac_flag": True, "frobenius_psi_max": 0.0, "qhigh": 1e3, "truncate_at_rational_offset": True,
                        "rational_offset_fraction": 0.2, "mtheta_vacuum": 960}
_INTEGRATOR_FIXED = {
    "Forward": {"eulerlagrange_tolerance": 1e-10, "save_interval": 1, "renorm_threshold": 1e3},
    "Riccati": {"eulerlagrange_tolerance": 1e-10, "save_interval": 1},
}


@dataclass(frozen=True, kw_only=True)
class GPECConfig:
    """GPEC settings of one stability run. All fields are keyword-only.

    Physics:
        n: toroidal mode number.
        wall: 'none' (no wall) or 'ideal_conformal' (an ideal wall at a
            constant distance from the plasma boundary).
        standoff_fraction: distance of the conformal wall, as a fraction of
            the plasma minor radius. Only used with wall='ideal_conformal'.
        qlow: the integration starts at the surface where q = min(q0, qlow).
    Numerics (GPEC's names):
        psilow: inner end of the radial domain [psi_N]. It must be less than
            0.995, the fixed outer end.
        psi_accuracy: accuracy target of the radial grid.
        mtheta: number of poloidal grid points.
        delta_mlow, delta_mhigh: extra poloidal harmonics below and above the
            resonant ones.
        singfac_min: distance |m - nq| at which the integration crosses a
            rational surface.
        algorithm: 'Forward' or 'Riccati' integration.
    Tearing threshold (used only for a state with kinetic profiles):
        ion_mass: main-ion mass in proton masses.
        chi_perp: perpendicular heat and toroidal momentum diffusivity
            [m^2/s], one value for all surfaces.
        Delta_crit uses the electron value of chi_perp; the other chi_perp
        values only enter GPEC's checks of its layer model. ion_mass has no
        effect on the results of run_gpec.
        delta_crit_model: 'fitzpatrick' or 'toroidal' model of Delta_crit.

    The defaults are the baseline settings of the DIII-D scans. Their
    numerical checks change these fields (core includes fine):
        fine = dataclasses.replace(config, psi_accuracy=2.5e-4, mtheta=1028,
                                   delta_mlow=12, delta_mhigh=12)
        core = dataclasses.replace(fine, psilow=1e-5)

    The constructor raises TypeError on a wrong type and ValueError on a
    value that GPEC can't use.
    """

    n: int = 1
    wall: str = "none"
    standoff_fraction: float = 0.5
    qlow: float = 1.02

    psilow: float = 1e-4
    psi_accuracy: float = 1e-3
    mtheta: int = 514
    delta_mlow: int = 8
    delta_mhigh: int = 8
    singfac_min: float = 1e-4
    algorithm: str = "Riccati"

    ion_mass: float = 2.0
    chi_perp: float = 1.0
    delta_crit_model: str = "fitzpatrick"

    def __post_init__(self):
        for name in ("n", "mtheta", "delta_mlow", "delta_mhigh"):
            value = getattr(self, name)
            if not isinstance(value, Integral) or isinstance(value, bool):
                raise TypeError(f"{name} must be an int, got {type(value).__name__}")
        for name in ("standoff_fraction", "qlow", "psilow", "psi_accuracy", "singfac_min", "ion_mass",
                     "chi_perp"):
            value = getattr(self, name)
            if not isinstance(value, Real) or isinstance(value, bool):
                raise TypeError(f"{name} must be a float, got {type(value).__name__}")
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite, got {value!r}")
        self._validate()

    def _validate(self):
        if self.n < 1:
            raise ValueError(f"n must be at least 1, got {self.n}")
        if self.wall not in _WALLS:
            raise ValueError(f"wall must be one of {_WALLS}, got {self.wall!r}")
        if self.standoff_fraction <= 0.0:
            raise ValueError(f"standoff_fraction must be positive, got {self.standoff_fraction!r}")
        if self.qlow < 0.0:
            raise ValueError(f"qlow must not be negative, got {self.qlow!r}")
        if not 0.0 < self.psilow < _PSIHIGH:
            raise ValueError(f"psilow must be in (0, {_PSIHIGH}), got {self.psilow!r}")
        if self.psi_accuracy <= 0.0:
            raise ValueError(f"psi_accuracy must be positive, got {self.psi_accuracy!r}")
        if self.mtheta < 4:
            raise ValueError(f"mtheta must be at least 4, got {self.mtheta}")
        for name in ("delta_mlow", "delta_mhigh"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must not be negative, got {getattr(self, name)}")
        if self.singfac_min <= 0.0:
            raise ValueError(f"singfac_min must be positive, got {self.singfac_min!r}")
        if self.algorithm not in _ALGORITHMS:
            raise ValueError(f"algorithm must be one of {_ALGORITHMS}, got {self.algorithm!r}")
        for name in ("ion_mass", "chi_perp"):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)!r}")
        if self.delta_crit_model not in _DELTA_CRIT_MODELS:
            raise ValueError(f"delta_crit_model must be one of {_DELTA_CRIT_MODELS}, got {self.delta_crit_model!r}")

    def _equilibrium_keywords(self):
        """Keywords of GPEC's PlasmaEquilibrium(dd; ...)."""
        return {**_EQUILIBRIUM_FIXED, "psilow": self.psilow, "psi_accuracy": self.psi_accuracy, "mtheta": self.mtheta}

    def _force_balance_keywords(self):
        """Keywords of GPEC's ForceBalanceProblem(equilibrium; ...), without the wall."""
        return {"nn": self.n, **_FORCE_BALANCE_FIXED, "qlow": self.qlow, "delta_mlow": self.delta_mlow,
                "delta_mhigh": self.delta_mhigh, "singfac_min": self.singfac_min}

    def _integrator_keywords(self):
        """Keywords of GPEC's Forward(; ...) or Riccati(; ...), as algorithm selects."""
        return dict(_INTEGRATOR_FIXED[self.algorithm])

    def _slayer_keywords(self):
        """Keywords of GPEC's InnerLayer.SLAYER.build_slayer_inputs, without zeff (from the state).

        dc_type is a str; GPEC takes a Julia Symbol.
        """
        return {"mu_i": self.ion_mass, "chi_perp_e": self.chi_perp, "chi_perp_i": self.chi_perp,
                "chi_tor": self.chi_perp, "dc_type": self.delta_crit_model}


_GPEC_PACKAGE = "GeneralizedPerturbedEquilibrium"
_GPEC_UUID = "462872dd-e066-4d2e-b993-6468b5239634"
_BRIDGE_FILE = Path(__file__).with_name("GPEC_bridge.jl")
_WARM_UP_FILE = Path(__file__).with_name("warm_up_state.npz")  # step 7 of the NSFsim history in examples/DIIID


@dataclass(frozen=True, eq=False, kw_only=True)
class GPECModel:
    """The loaded GPEC Julia module and the provenance of its runs. Make it with load_gpec.

    bridge: the Julia module GPECBridge of GPEC_bridge.jl, which runs GPEC.
    provenance: gpec_revision (git describe of GPEC_ROOT, None if git fails),
        julia_version, julia_threads.
    """

    gpec: object
    bridge: object
    provenance: dict


def _register_gpec():
    """Add GPEC to the Julia project of juliapkg, if it is not there with the path GPEC_ROOT.

    The juliapkg lock covers the read and the write: juliapkg.add writes the
    file in place, and a process that reads a partial file resolves the
    project again. The lock is free on return, because juliapkg.resolve takes it.
    """
    import juliapkg
    from filelock import FileLock
    state = juliapkg.state.STATE
    entry = {"uuid": _GPEC_UUID, "dev": True, "path": str(GPEC_ROOT)}
    with FileLock(Path(state["project"]) / "lock.pid"):
        if juliapkg.deps.load_cur_deps().get("packages", {}).get(_GPEC_PACKAGE) != entry:
            juliapkg.add(_GPEC_PACKAGE, _GPEC_UUID, path=str(GPEC_ROOT), dev=True)
    state["resolved"] = False  # The next resolve compares the project with its files.


def load_gpec():
    """Load GPEC into the Julia session of this process and return it as a GPECModel.

    Load GPEC once, before a scan or a time loop, and give the same GPECModel
    to each run. The first call in a venv adds GPEC to the juliapkg project
    and resolves it again; this can take about 10 minutes. That call must come
    before Julia starts in the process (for example before load_eped_model).
    The load runs GPEC once on a packaged equilibrium (DIII-D, from NSFsim) with
    GPECConfig(), so that Julia compiles the run here and not in the first run.
    A config with a wall or with Forward compiles more on its first run.
    Julia is not safe across fork, so parallel runs must start their
    processes with 'spawn'. These processes can call load_gpec at the same
    moment: if the project must be resolved, one process does it and the
    others wait. See "Parallel jobs" in docs/gpec.md.
    """
    if GPEC_ROOT is None:
        raise RuntimeError("GPEC is not checked out. Run: git submodule update --init dependencies/GPEC")
    import juliapkg
    _register_gpec()
    if "juliacall" in sys.modules and not juliapkg.resolve(dry_run=True):
        raise RuntimeError("GPEC is not yet in the Julia project, and Julia already runs in this process. "
                           "Call load_gpec() once in a new process before Julia starts.")
    juliapkg.resolve()
    from juliacall import Main as jl
    jl.seval(f"using {_GPEC_PACKAGE}")
    bridge = jl.seval(f'include(raw"{_BRIDGE_FILE}")')
    provenance = {"gpec_revision": _gpec_revision(),
                  "julia_version": str(jl.seval("string(VERSION)")),
                  "julia_threads": int(jl.seval("Threads.nthreads()"))}
    model = GPECModel(gpec=getattr(jl, _GPEC_PACKAGE), bridge=bridge, provenance=provenance)
    run_gpec(_warm_up_state(), model)
    return model


def _warm_up_state():
    with np.load(_WARM_UP_FILE) as data:
        return StabilityPlasmaState(**{name: data[name] for name in data.files})


def _gpec_revision():
    try:
        out = subprocess.run(["git", "-C", str(GPEC_ROOT), "describe", "--always", "--tags", "--dirty"],
                             capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


_STABILITIES = ("stable", "unstable", "inconclusive")
_SYMMETRY_TOL = 1e-3  # Limit of the asymmetry and imaginary-energy checks (from the DIII-D scans; basis not documented).
_DELTA_W_TOL = 1e-8  # |delta_W| at or below this value is marginal.


def _classify(*, delta_W, delta_W_imag, beta_N, imag_energy_fraction, plasma_asymmetry, vacuum_asymmetry,
              internal_crossings):
    """The verdict on ideal stability: 'stable', 'unstable' or 'inconclusive'.

    The verdict is inconclusive if a check value is not finite or fails, if
    GPEC gave no crossing count (internal_crossings < 0), or if delta_W is
    marginal. A zero crossing of the fixed-boundary criterion, or delta_W < 0,
    is unstable.
    """
    checks = (delta_W, delta_W_imag, beta_N, imag_energy_fraction, plasma_asymmetry, vacuum_asymmetry)
    if not all(math.isfinite(value) for value in checks):
        return "inconclusive"
    if max(imag_energy_fraction, plasma_asymmetry, vacuum_asymmetry) >= _SYMMETRY_TOL:
        return "inconclusive"
    if internal_crossings < 0:
        return "inconclusive"
    if internal_crossings > 0 or delta_W < -_DELTA_W_TOL:
        return "unstable"
    if delta_W <= _DELTA_W_TOL:
        return "inconclusive"
    return "stable"


@dataclass(frozen=True, kw_only=True)
class RationalSurface:
    """One rational surface q = m/n of the solved domain.

    m, n: poloidal and toroidal mode number.
    psi_N, q: place of the surface and q there.
    r_s: minor radius of the surface [m], from the equilibrium only:
        sqrt(R_axis/pi * I), with I the integral of dA/R over the
        cross-section inside the surface. If F is constant there, r_s is
        rho_tor = sqrt(Phi/(pi*B0)) for B0 = |F|/R_axis, with Phi the
        toroidal flux [Wb]; for B0 = |F|/R_ref,
        rho_tor = r_s * sqrt(R_ref/R_axis). A change of F with psi_N makes
        these relations approximate. Use psi_N to find the surface on another
        radial grid.
    delta_prime: tearing stability index Delta' (real part of the diagonal of
        GPEC's Delta' matrix), referenced to psi_N (GPEC's normalization).
        Positive drives tearing. None when GPEC gives no Delta' matrix (for
        example with algorithm 'Forward') or a matrix that does not match the
        surface list; GPECResult.warnings tells the second case.
    delta_prime_rs: Delta' referenced to r_s: x = (r - r_s)/r_s, from the
        equilibrium only. It is K^(2*alpha) * delta_prime,
        K = r_s * dpsi_N/dr, alpha the Mercier exponent (GPEC's conversion).
        delta_prime_rs / r_s is Delta' in 1/m when alpha = 1/2 (zero
        pressure gradient). None when delta_prime is None.
    delta_crit: Glasser threshold Delta_crit of GPEC's SLAYER inner-layer
        model (GPECConfig.delta_crit_model), referenced to r_s.
    delta_eff: delta_prime_rs - delta_crit. Positive means that the classical
        tearing mode is unstable by the Glasser criterion (without the
        diamagnetic and rotation effects of the layer). delta_crit is negative
        when the resistive interchange index D_R > 0. Then delta_eff can be
        positive also when Delta' is negative, so delta_eff > 0 alone does not
        show a tearing drive: look at the sign of delta_prime_rs.
        delta_eff < 0 does not mean stable to neoclassical tearing modes: the
        model has no bootstrap drive.
    delta_prime, delta_prime_rs and delta_eff have no meaning at
    ideal-unstable points: Delta' passes through the ideal-kink pole.
    delta_crit and delta_eff are None for a state without kinetic profiles.
    They are also None on each surface where GPEC cannot compute the layer
    parameters (for example, it rejects the profiles there); the other
    surfaces keep their values, and GPECResult.warnings names the surface and
    gives the reason. delta_eff is also None when delta_prime is None.
    """

    m: int
    n: int
    psi_N: float
    q: float
    r_s: float
    delta_prime: float | None
    delta_prime_rs: float | None
    delta_crit: float | None
    delta_eff: float | None


@dataclass(frozen=True, eq=False, kw_only=True)
class GPECResult:
    """The result of one GPEC run, for the toroidal mode number and wall of its config.

    stability: 'stable', 'unstable' or 'inconclusive' (see the checks below).
        'stable' means no ideal instability was found for this n, wall and
        radial domain. It is not a beta limit, and it does not include
        tearing modes (see rational_surfaces).
    delta_W, delta_W_imag: real and imaginary part of the total energy of the
        least stable free-boundary mode (GPEC's normalization).
    delta_W_plasma, delta_W_vacuum: real plasma and vacuum parts of delta_W.
    mode_m, mode_m_share: the poloidal mode number m with the largest share
        of the least stable mode's |amplitude|^2, and that share (0 to 1).
    beta_N, q0: normalized beta and q on the axis, from GPEC's equilibrium.
    internal_crossings: zero crossings of the fixed-boundary stability
        criterion; -1 if GPEC gave no count. The count can be wrong (see
        docs/gpec.md).
    crossings: (psi_N, q) of each counted crossing; GPEC gives psi_N to 3
        decimals.
    rational_surfaces: a RationalSurface for each rational surface of the
        solved domain, core to edge; surfaces(m, n) gives those of one m and n.
    Numerical checks (the verdict is inconclusive at 1e-3 or more):
        imag_energy_fraction: |imaginary part| of the energy over |plasma
            energy| + |vacuum energy|.
        plasma_asymmetry, vacuum_asymmetry: relative antisymmetric part of
            the plasma and vacuum energy matrices.
    psi_N_start, psi_N_end: the radial domain that GPEC solved.
    radial_nodes, poloidal_modes: grid sizes.
    warnings: GPEC's own warning texts (for example, on the accuracy of
        Delta' at a surface) and the texts of this interface: one for each
        surface m/n where GPEC cannot compute Delta_crit from the kinetic
        profiles ('Delta_crit not computed at m/n: reason'), one when the
        Delta' matrix does not match the surface list, and one when the q of
        the state does not match GPEC's q (see StabilityPlasmaState).
    provenance: GPEC revision, Julia version and threads.
    config: the GPECConfig of the run.
    """

    stability: str
    delta_W: float
    delta_W_imag: float
    delta_W_plasma: float
    delta_W_vacuum: float
    mode_m: int
    mode_m_share: float
    beta_N: float
    q0: float
    internal_crossings: int
    crossings: tuple
    rational_surfaces: tuple
    imag_energy_fraction: float
    plasma_asymmetry: float
    vacuum_asymmetry: float
    psi_N_start: float
    psi_N_end: float
    radial_nodes: int
    poloidal_modes: int
    warnings: tuple
    provenance: dict
    config: GPECConfig

    def __post_init__(self):
        if self.stability not in _STABILITIES:
            raise ValueError(f"stability must be one of {_STABILITIES}, got {self.stability!r}")
        object.__setattr__(self, "crossings", tuple(tuple(crossing) for crossing in self.crossings))
        object.__setattr__(self, "rational_surfaces", tuple(self.rational_surfaces))
        object.__setattr__(self, "warnings", tuple(self.warnings))
        object.__setattr__(self, "provenance", dict(self.provenance))

    def surfaces(self, m, n):
        """A tuple of each RationalSurface m/n of the solved domain, core to edge; empty if there is none.

        With reversed shear, q = m/n can occur at two psi_N, thus there can be
        two surfaces. All surfaces of a run have the toroidal mode number of
        its config.
        """
        return tuple(s for s in self.rational_surfaces if (s.m, s.n) == (m, n))

    def to_dict(self):
        """The fields as a dict of deep copies, with config as a dict."""
        return dataclasses.asdict(self)

    def __reduce__(self):
        return _rebuild, (type(self), _field_values(self))


class GPECRunError(RuntimeError):
    """A GPEC run failed in Julia. warnings holds the GPEC warnings given before the failure."""

    def __init__(self, message, warnings=()):
        super().__init__(message)
        self.warnings = tuple(warnings)

    def __reduce__(self):
        return type(self), (self.args[0], self.warnings)


_FLOAT_DIAGNOSTICS = ("delta_W", "delta_W_imag", "delta_W_plasma", "delta_W_vacuum", "mode_m_share", "beta_N", "q0",
                      "imag_energy_fraction", "plasma_asymmetry", "vacuum_asymmetry", "psi_N_start", "psi_N_end")
_INT_DIAGNOSTICS = ("mode_m", "internal_crossings", "radial_nodes", "poloidal_modes")
_TEARING_VALUES = ("delta_prime", "delta_prime_rs", "delta_crit", "delta_eff")  # float or None


def run_gpec(state, model, config=GPECConfig()):
    """Run GPEC for one equilibrium, in memory, and return a GPECResult.

    state: StabilityPlasmaState.
    model: GPECModel from load_gpec. Load it once and give it to each run.
    config: GPECConfig.

    Raises TypeError on arguments of a wrong type, before GPEC starts.
    Raises GPECRunError, with the GPEC warnings given so far, if GPEC fails.
    If GPEC cannot compute the layer parameters of a surface (for example, it
    rejects the kinetic profiles there), the run does not fail (see
    RationalSurface).
    """
    if not isinstance(state, StabilityPlasmaState):
        raise TypeError(f"state must be a StabilityPlasmaState, got {type(state).__name__}")
    if not isinstance(model, GPECModel):
        raise TypeError(f"model must be a GPECModel (see load_gpec), got {type(model).__name__}")
    if not isinstance(config, GPECConfig):
        raise TypeError(f"config must be a GPECConfig, got {type(config).__name__}")
    bridge = model.bridge
    standoff_fraction = None if config.wall == "none" else config.standoff_fraction
    kinetics = _kinetic_inputs(state)
    diagnostics, error, warnings = bridge.evaluate(
        bridge.namedtuple(**_gpec_inputs(state)), bridge.namedtuple(**config._equilibrium_keywords()),
        bridge.namedtuple(**config._force_balance_keywords()), bridge.namedtuple(**config._integrator_keywords()),
        config.algorithm, standoff_fraction, None if kinetics is None else bridge.namedtuple(**kinetics),
        bridge.namedtuple(**config._slayer_keywords()))
    warnings = tuple(str(w) for w in warnings)
    if error is not None:
        raise GPECRunError(str(error), warnings)
    values = {name: float(getattr(diagnostics, name)) for name in _FLOAT_DIAGNOSTICS}
    values.update({name: int(getattr(diagnostics, name)) for name in _INT_DIAGNOSTICS})
    values["crossings"] = tuple((float(psi_N), float(q))
                                for psi_N, q in zip(diagnostics.crossing_psi_N, diagnostics.crossing_q))
    values["rational_surfaces"] = tuple(
        RationalSurface(m=int(s.m), n=int(s.n), psi_N=float(s.psi_N), q=float(s.q), r_s=float(s.r_s),
                        **{name: None if (v := getattr(s, name)) is None else float(v) for name in _TEARING_VALUES})
        for s in diagnostics.rational_surfaces)
    stability = _classify(**{name: values[name] for name in (
        "delta_W", "delta_W_imag", "beta_N", "imag_energy_fraction", "plasma_asymmetry", "vacuum_asymmetry",
        "internal_crossings")})
    return GPECResult(stability=stability, **values, warnings=warnings, provenance=dict(model.provenance),
                      config=config)


@dataclass(frozen=True, kw_only=True)
class BetaLimit:
    """The beta limit of a scan, from beta_limit.

    status: 'bracketed', 'insufficient_points', 'invalid_beta_order',
        'blocked_by_failed_screening', 'fixed_boundary_unstable',
        'lowest_point_already_unstable' or 'no_unstable_point_in_scan'.
    beta_N: the linear zero of delta_W between the two bracket points. The
        bracket is the resolution of the scan; the interpolation adds no
        equilibrium. None unless status is 'bracketed'.
    bracket: (beta_N of the last point with delta_W > 0, beta_N of the first
        point with delta_W <= 0). None unless status is 'bracketed'.
    points: indices of the points that set the status (the two bracket
        points, or the one point that stopped the scan).
    """

    status: str
    beta_N: float | None = None
    bracket: tuple | None = None
    points: tuple = ()


def beta_limit(beta_N, delta_W, stability=None, internal_crossings=None):
    """The first stable-to-unstable bracket of a scan and the zero of delta_W in it.

    beta_N, delta_W: one value per point, in scan order. The points are not
        sorted: beta_N must increase strictly in the given order.
    stability: None, or the stability of each point (GPECResult.stability).
        An 'inconclusive' point at or before the bracket stops the scan.
    internal_crossings: None, or the crossing count of each point
        (GPECResult.internal_crossings). A point with a crossing at or before
        the bracket stops the scan: its delta_W does not give the stability
        of the free-boundary mode.

    A point is unstable if delta_W <= 0. Points after the first bracket have
    no effect. Returns a BetaLimit. Raises ValueError on arguments of a wrong
    shape, an unknown stability value or a crossing count of a wrong length.
    """
    beta_N = np.asarray(beta_N, dtype=np.float64)
    delta_W = np.asarray(delta_W, dtype=np.float64)
    if beta_N.ndim != 1 or beta_N.shape != delta_W.shape:
        raise ValueError(f"beta_N and delta_W must be 1D arrays of one length, got {beta_N.shape} and {delta_W.shape}")
    if stability is not None:
        stability = tuple(stability)
        if len(stability) != len(beta_N):
            raise ValueError(f"stability must have one value per point ({len(beta_N)}), got {len(stability)}")
        unknown = set(stability) - set(_STABILITIES)
        if unknown:
            raise ValueError(f"stability values must be in {_STABILITIES}, got {sorted(unknown)}")
    if internal_crossings is not None:
        internal_crossings = tuple(internal_crossings)
        if len(internal_crossings) != len(beta_N):
            raise ValueError(f"internal_crossings must have one value per point ({len(beta_N)}), "
                             f"got {len(internal_crossings)}")
    if len(beta_N) < 2:
        return BetaLimit(status="insufficient_points")
    for i in range(len(beta_N)):
        if stability is not None and stability[i] == "inconclusive":
            return BetaLimit(status="blocked_by_failed_screening", points=(i,))
        if internal_crossings is not None and internal_crossings[i] > 0:
            return BetaLimit(status="fixed_boundary_unstable", points=(i,))
        if not (math.isfinite(beta_N[i]) and math.isfinite(delta_W[i])) or (i and beta_N[i] <= beta_N[i - 1]):
            return BetaLimit(status="invalid_beta_order", points=(i,))
        if delta_W[i] <= 0.0:
            if i == 0:
                return BetaLimit(status="lowest_point_already_unstable", points=(0,))
            b0, b1, w0, w1 = beta_N[i - 1], beta_N[i], delta_W[i - 1], delta_W[i]
            return BetaLimit(status="bracketed", beta_N=float(b0 - w0 * (b1 - b0) / (w1 - w0)),
                             bracket=(float(b0), float(b1)), points=(i - 1, i))
    return BetaLimit(status="no_unstable_point_in_scan")
