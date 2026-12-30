"""_classify, GPECResult and GPECRunError."""
import dataclasses
import math
import pickle

import pytest

from plasma_limits.mhd_stability.GPEC_interface import GPECConfig, GPECResult, GPECRunError, RationalSurface, _classify

# Check values of a clean, stable run (case_08).
STABLE = dict(delta_W=0.596, delta_W_imag=-1e-13, beta_N=2.24, imag_energy_fraction=1e-13,
              plasma_asymmetry=1e-12, vacuum_asymmetry=0.0, internal_crossings=0)

CASES = {
    "stable": ({}, "stable"),
    "negative_energy": ({"delta_W": -1.62}, "unstable"),
    "internal_crossing": ({"internal_crossings": 2}, "unstable"),
    "internal_crossing_with_positive_energy": ({"internal_crossings": 1, "delta_W": 5.0}, "unstable"),
    "no_crossing_count": ({"internal_crossings": -1}, "inconclusive"),
    "no_crossing_count_negative_energy": ({"internal_crossings": -1, "delta_W": -1.0}, "inconclusive"),
    "marginal_positive": ({"delta_W": 1e-8}, "inconclusive"),
    "marginal_negative": ({"delta_W": -1e-8}, "inconclusive"),
    "just_below_marginal": ({"delta_W": -1.1e-8}, "unstable"),
    "nan_energy": ({"delta_W": math.nan}, "inconclusive"),
    "inf_beta": ({"beta_N": math.inf}, "inconclusive"),
    "nan_imag": ({"delta_W_imag": math.nan}, "inconclusive"),
    "plasma_asymmetry": ({"plasma_asymmetry": 1e-3}, "inconclusive"),
    "vacuum_asymmetry": ({"vacuum_asymmetry": 2e-3}, "inconclusive"),
    "imag_fraction": ({"imag_energy_fraction": 1e-3, "delta_W": -1.0}, "inconclusive"),
    "checks_just_pass": ({"plasma_asymmetry": 9.9e-4, "vacuum_asymmetry": 9.9e-4, "imag_energy_fraction": 9.9e-4},
                         "stable"),
}


@pytest.mark.parametrize("change, expected", CASES.values(), ids=CASES.keys())
def test_classify(change, expected):
    assert _classify(**{**STABLE, **change}) == expected


def _result(**changes):
    values = dict(stability="stable", delta_W=0.596, delta_W_imag=-1e-13, delta_W_plasma=-1.2, delta_W_vacuum=1.796,
                  mode_m=5, mode_m_share=0.87, beta_N=2.24, q0=1.037, internal_crossings=0, crossings=[],
                  rational_surfaces=[RationalSurface(m=2, n=1, psi_N=0.625, q=2.0, r_s=0.5, delta_prime=358.8,
                                                     delta_prime_rs=315.4, delta_crit=27.7, delta_eff=287.7),
                                     RationalSurface(m=3, n=1, psi_N=0.82, q=3.0, r_s=0.6, delta_prime=None,
                                                     delta_prime_rs=None, delta_crit=None, delta_eff=None)],
                  imag_energy_fraction=1e-13, plasma_asymmetry=1e-12, vacuum_asymmetry=0.0,
                  psi_N_start=1e-4, psi_N_end=0.983, radial_nodes=400, poloidal_modes=35,
                  warnings=["edge q is high"], provenance={"gpec_rev": "d2b9602"}, config=GPECConfig())
    return GPECResult(**{**values, **changes})


def test_result_fields_are_keyword_only_and_frozen():
    result = _result()
    assert result.warnings == ("edge q is high",)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.delta_W = 0.0
    with pytest.raises(TypeError):
        GPECResult("stable")


def test_result_crossings_are_tuples():
    assert _result(crossings=[[0.97, 4.71]]).crossings == ((0.97, 4.71),)


def test_result_rational_surfaces_are_a_tuple():
    assert type(_result().rational_surfaces) is tuple


def test_result_surfaces():
    result = _result()
    inner, outer = result.rational_surfaces
    assert result.surfaces(3, 1) == (outer,)
    assert result.surfaces(4, 1) == ()
    assert result.surfaces(2, 2) == ()  # the run has n = 1
    second = dataclasses.replace(inner, psi_N=0.9)  # reversed shear: q = 2 at two psi_N
    assert _result(rational_surfaces=[inner, outer, second]).surfaces(2, 1) == (inner, second)


def test_result_rejects_unknown_stability():
    with pytest.raises(ValueError, match="stability must be one of"):
        _result(stability="marginal")


def test_result_copies_provenance():
    provenance = {"gpec_rev": "d2b9602"}
    result = _result(provenance=provenance)
    provenance["gpec_rev"] = "changed"
    assert result.provenance == {"gpec_rev": "d2b9602"}


def test_to_dict():
    d = _result().to_dict()
    assert d["delta_W"] == 0.596
    assert d["config"] == dataclasses.asdict(GPECConfig())
    assert d["warnings"] == ("edge q is high",)
    assert d["rational_surfaces"] == (
        {"m": 2, "n": 1, "psi_N": 0.625, "q": 2.0, "r_s": 0.5, "delta_prime": 358.8, "delta_prime_rs": 315.4,
         "delta_crit": 27.7, "delta_eff": 287.7},
        {"m": 3, "n": 1, "psi_N": 0.82, "q": 3.0, "r_s": 0.6, "delta_prime": None, "delta_prime_rs": None,
         "delta_crit": None, "delta_eff": None})


def test_result_pickles():
    result = _result()
    copied = pickle.loads(pickle.dumps(result))
    assert copied.to_dict() == result.to_dict()
    assert copied.rational_surfaces == result.rational_surfaces


def test_run_error_keeps_message_and_warnings():
    error = pickle.loads(pickle.dumps(GPECRunError("solve failed", ["warning 1", "warning 2"])))
    assert str(error) == "solve failed"
    assert error.warnings == ("warning 1", "warning 2")
    assert isinstance(error, RuntimeError)
