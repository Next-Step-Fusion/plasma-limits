"""GPECConfig: defaults and checks."""
import dataclasses

import pytest

from plasma_limits.mhd_stability.GPEC_interface import GPECConfig

# The baseline settings of PR #5 (solver_settings() with preset='baseline'), with the settings of its
# riccati preset for the integrator (algorithm, singfac_min).
BASELINE = dict(n=1, wall="none", standoff_fraction=0.5, qlow=1.02, psilow=1e-4, psi_accuracy=1e-3,
                mtheta=514, delta_mlow=8, delta_mhigh=8, singfac_min=1e-4, algorithm="Riccati")
# The tearing threshold settings of the PR #2 notebook.
TEARING = dict(ion_mass=2.0, chi_perp=1.0, delta_crit_model="fitzpatrick")


def test_defaults_are_the_baseline():
    assert dataclasses.asdict(GPECConfig()) == {**BASELINE, **TEARING}


def test_positional_arguments_rejected():
    with pytest.raises(TypeError):
        GPECConfig(2)


def test_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        GPECConfig().n = 2


def test_presets_of_the_docstring():
    fine = dataclasses.replace(GPECConfig(), psi_accuracy=2.5e-4, mtheta=1028, delta_mlow=12, delta_mhigh=12)
    core = dataclasses.replace(fine, psilow=1e-5)
    assert (core.psilow, core.mtheta) == (1e-5, 1028)


def test_valid_values_pass():
    GPECConfig(n=2, wall="ideal_conformal", standoff_fraction=1, qlow=0, psilow=0.9, mtheta=4,
               delta_mlow=0, delta_mhigh=0,
               ion_mass=3, chi_perp=0.5, delta_crit_model="toroidal")


TYPE_ERRORS = {
    "n_float": dict(n=1.0),
    "n_bool": dict(n=True),
    "mtheta_str": dict(mtheta="514"),
    "qlow_str": dict(qlow="1.02"),
    "psilow_bool": dict(psilow=False),
    "ion_mass_str": dict(ion_mass="2"),
    "chi_perp_bool": dict(chi_perp=True),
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
    "ion_mass_zero": (dict(ion_mass=0.0), "ion_mass must be positive"),
    "ion_mass_nan": (dict(ion_mass=float("nan")), "ion_mass must be finite"),
    "chi_perp_negative": (dict(chi_perp=-1.0), "chi_perp must be positive"),
    "chi_perp_inf": (dict(chi_perp=float("inf")), "chi_perp must be finite"),
    "delta_crit_model": (dict(delta_crit_model="lar"), "delta_crit_model must be one of"),
}


@pytest.mark.parametrize("change, match", VALUE_ERRORS.values(), ids=VALUE_ERRORS.keys())
def test_invalid_value_raises(change, match):
    with pytest.raises(ValueError, match=match):
        GPECConfig(**change)


def _pr5_solver_settings(preset):
    """PR #5's GPECConfig(preset=...).solver_settings(), written out."""
    fine = preset != "baseline"
    return {
        "equilibrium": {"eq_type": "efit", "eq_filename": "", "jac_type": "hamada", "grid_type": "auto", "mpsi": 0,
                        "psilow": 1e-5 if preset == "core" else 1e-4, "psihigh": 0.995,
                        "psi_accuracy": 0.00025 if fine else 0.001, "mtheta": 1028 if fine else 514,
                        "flux_surface_rtol": 1e-10},
        "force_balance": {"nn": 1, "vac_flag": True, "frobenius_psi_max": 0.0, "qlow": 1.02, "qhigh": 1e3,
                          "truncate_at_rational_offset": True, "rational_offset_fraction": 0.2,
                          "delta_mlow": 12 if fine else 8, "delta_mhigh": 12 if fine else 8, "mtheta_vacuum": 960,
                          "singfac_min": 1e-6},
        "algorithm": "Forward",
        "integration": {"eulerlagrange_tolerance": 1e-10, "save_interval": 1, "renorm_threshold": 1e3},
    }


def _preset(name):
    fine = dataclasses.replace(GPECConfig(), psi_accuracy=2.5e-4, mtheta=1028, delta_mlow=12, delta_mhigh=12)
    return {"baseline": GPECConfig(), "fine": fine, "core": dataclasses.replace(fine, psilow=1e-5)}[name]


@pytest.mark.parametrize("preset", ["baseline", "fine", "core"])
def test_keywords_equal_pr5_settings(preset):
    config, expected = _preset(preset), _pr5_solver_settings(preset)
    equilibrium = dict(expected["equilibrium"])
    # PlasmaEquilibrium(dd) sets eq_type="imas"; psi goes in Wb/rad (COCOS 2).
    del equilibrium["eq_type"], equilibrium["eq_filename"]
    equilibrium["imas_cocos"] = 2
    force_balance = {**expected["force_balance"], "singfac_min": 1e-4}  # as PR #5's riccati preset
    integrator = dict(expected["integration"])
    del integrator["renorm_threshold"]  # GPEC's Riccati has no such field.
    assert config._equilibrium_keywords() == equilibrium
    assert config._force_balance_keywords() == force_balance
    assert config.algorithm == "Riccati"
    assert config._integrator_keywords() == integrator
    forward = dataclasses.replace(config, algorithm=expected["algorithm"])
    assert forward._integrator_keywords() == expected["integration"]


def test_keywords_follow_the_fields():
    config = GPECConfig(n=3, qlow=1.5)
    assert config._force_balance_keywords()["nn"] == 3
    assert config._force_balance_keywords()["qlow"] == 1.5


def test_slayer_keywords_equal_the_notebook_call():
    assert GPECConfig()._slayer_keywords() == {"mu_i": 2.0, "chi_perp_e": 1.0, "chi_perp_i": 1.0, "chi_tor": 1.0,
                                               "dc_type": "fitzpatrick"}


def test_slayer_keywords_follow_the_fields():
    config = GPECConfig(ion_mass=3.0, chi_perp=0.5, delta_crit_model="toroidal")
    assert config._slayer_keywords() == {"mu_i": 3.0, "chi_perp_e": 0.5, "chi_perp_i": 0.5, "chi_tor": 0.5,
                                         "dc_type": "toroidal"}


def test_keywords_are_new_dicts():
    config = GPECConfig()
    for method in (config._equilibrium_keywords, config._force_balance_keywords, config._integrator_keywords,
                   config._slayer_keywords):
        method()["psilow"] = -1.0
        assert method().get("psilow") != -1.0
