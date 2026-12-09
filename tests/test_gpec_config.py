"""GPECConfig: defaults and checks."""
import dataclasses

import pytest

from plasma_limits.mhd_stability.GPEC_interface import GPECConfig

# The baseline settings of PR #5 (solver_settings() with preset='baseline').
BASELINE = dict(n=1, wall="none", standoff_fraction=0.5, qlow=1.02, psilow=1e-4, psi_accuracy=1e-3,
                mtheta=514, delta_mlow=8, delta_mhigh=8, singfac_min=1e-6, algorithm="Forward")


def test_defaults_are_the_baseline():
    assert dataclasses.asdict(GPECConfig()) == BASELINE


def test_positional_arguments_rejected():
    with pytest.raises(TypeError):
        GPECConfig(2)


def test_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        GPECConfig().n = 2


def test_presets_of_the_docstring():
    fine = dataclasses.replace(GPECConfig(), psi_accuracy=2.5e-4, mtheta=1028, delta_mlow=12, delta_mhigh=12)
    core = dataclasses.replace(fine, psilow=1e-5)
    riccati = dataclasses.replace(fine, algorithm="Riccati", singfac_min=1e-4)
    assert (core.psilow, core.mtheta) == (1e-5, 1028)
    assert (riccati.algorithm, riccati.singfac_min, riccati.delta_mhigh) == ("Riccati", 1e-4, 12)


def test_valid_values_pass():
    GPECConfig(n=2, wall="ideal_conformal", standoff_fraction=1, qlow=0, psilow=0.9, mtheta=4,
               delta_mlow=0, delta_mhigh=0)


TYPE_ERRORS = {
    "n_float": dict(n=1.0),
    "n_bool": dict(n=True),
    "mtheta_str": dict(mtheta="514"),
    "qlow_str": dict(qlow="1.02"),
    "psilow_bool": dict(psilow=False),
}


@pytest.mark.parametrize("change", TYPE_ERRORS.values(), ids=TYPE_ERRORS.keys())
def test_wrong_type_raises(change):
    with pytest.raises(TypeError, match=f"{next(iter(change))} must be"):
        GPECConfig(**change)


VALUE_ERRORS = {
    "n_zero": (dict(n=0), "n must be at least 1"),
    "wall": (dict(wall="resistive"), "wall must be one of"),
    "standoff_zero": (dict(standoff_fraction=0.0), "standoff_fraction must be positive"),
    "standoff_nan": (dict(standoff_fraction=float("nan")), "standoff_fraction must be finite"),
    "qlow_negative": (dict(qlow=-0.1), "qlow must not be negative"),
    "psilow_zero": (dict(psilow=0.0), r"psilow must be in \(0, 0.995\)"),
    "psilow_at_psihigh": (dict(psilow=0.995), r"psilow must be in \(0, 0.995\)"),
    "psi_accuracy_zero": (dict(psi_accuracy=0.0), "psi_accuracy must be positive"),
    "mtheta_small": (dict(mtheta=3), "mtheta must be at least 4"),
    "delta_mlow_negative": (dict(delta_mlow=-1), "delta_mlow must not be negative"),
    "delta_mhigh_negative": (dict(delta_mhigh=-1), "delta_mhigh must not be negative"),
    "singfac_min_zero": (dict(singfac_min=0.0), "singfac_min must be positive"),
    "singfac_min_inf": (dict(singfac_min=float("inf")), "singfac_min must be finite"),
    "algorithm": (dict(algorithm="forward"), "algorithm must be one of"),
}


@pytest.mark.parametrize("change, match", VALUE_ERRORS.values(), ids=VALUE_ERRORS.keys())
def test_invalid_value_raises(change, match):
    with pytest.raises(ValueError, match=match):
        GPECConfig(**change)
