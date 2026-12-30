"""GPEC runs on the DIII-D data of examples/DIIID/ against stored reference values."""
import dataclasses
from pathlib import Path

import numpy as np
import pytest

from plasma_limits.mhd_stability.GPEC_interface import GPECConfig, run_gpec

pytestmark = pytest.mark.integration

INPUTS = Path(__file__).parents[1] / "examples" / "DIIID" / "inputs"
HISTORY = INPUTS / "nsfsim" / "simulation_history.h5"
WALL = GPECConfig(wall="ideal_conformal")
Q_FACTOR = 2.32  # history step 7: q95 4.31 -> 10.0, 11 rational surfaces (3/1 ... 13/1), no 2/1
# GPEC v2.0.1-137-gd2b960296, Julia 1.11.9, 1 thread, Ubuntu 24.04, Intel Xeon E-2174G. n = 1, GPECConfig() and WALL.
# Very small changes of the input move delta_W by 1e-5 and Delta' by more, so another machine can need new values.
# Run -> (stability, internal_crossings, mode_m, delta_W, delta_W_plasma, beta_N, q0, psi_N_end)
REFERENCE = {
    "step_07": ("stable", 0, 5, 1.7724143126172076, -0.6474470564958082, 2.5606182266988844, 1.053258975007122,
                0.9816669076784219),
    "step_13": ("unstable", 0, 6, -1.2123378975318304, -13.31034297861507, 2.9878134803944576, 1.0614668711572948,
                0.9794708595613777),
    "step_07_wall": ("stable", 0, 5, 2.0566755351985693, 0.8275529010583148, 2.5606182266988844, 1.053258975007122,
                     0.9816669076784219),
    "step_13_wall": ("stable", 0, 6, 1.3983962100656457, -4.676102890891148, 2.9878134803944576, 1.0614668711572948,
                     0.9794708595613777),
    "step_07_q_scaled": ("stable", 0, 13, 0.845820352634193, 0.6043028037498167, 1.103714748758577, 2.455957522449624,
                         0.9911808136733188),
    "case_04": ("stable", 0, 6, 0.1965221311995476, -3.2901017147564278, 2.1329940561868104, 1.0534172705940257,
                0.989407249467752),
    "case_06": ("unstable", 0, 6, -0.19207662261881148, -4.281238943401529, 2.492242806889825, 1.035363095116329,
                0.987943920394965),
}
# Run -> one (m, n, delta_prime, delta_prime_rs, delta_crit, delta_eff) per rational surface, core to edge.
# step_13 is ideal unstable: its Delta' values have no physical meaning, they only catch numerical changes.
# None: not checked. Delta' of 3/1 and 4/1 in the q-scaled run changes by its own size with noise of 1e-12 on psi.
TEARING = {
    "step_07": [(2, 1, 56.30159771940729, 49.914850761372335, 57.759101618604156, -7.84425085723182),
                (3, 1, 14.87644168385522, 13.956610264867376, 32.15104591055841, -18.194435645691033),
                (4, 1, -12.901932649059745, -11.094514937476836, 15.657133715370055, -26.75164865284689),
                (5, 1, -30.14619153783302, -23.102124867262866, 5.60748612231431, -28.709610989577175)],
    "step_13": [(2, 1, -241.18445583369737, -214.3881614536961, 69.21254256128623, -283.60070401498234),
                (3, 1, -98.76482255079742, -92.46114822100748, 38.67890964079505, -131.14005786180252),
                (4, 1, -69.73105745200894, -59.723090992204206, 19.55399325067639, -79.27708424288059),
                (5, 1, -91.24463073815244, -69.7451362571687, 7.432090796212129, -77.17722705338082)],
    "step_07_wall": [(2, 1, 32.33757806014917, 28.669264252516612, 57.759101618604156, -29.089837366087544),
                     (3, 1, 3.7114932822044047, 3.4820064059146976, 32.15104591055841, -28.669039504643713),
                     (4, 1, -19.467308487532453, -16.74015441579122, 15.657133715370055, -32.397288131161275),
                     (5, 1, -38.97630431845516, -29.868961991412913, 5.60748612231431, -35.47644811372722)],
    "step_13_wall": [(2, 1, 146.5446476025614, 130.26311111880293, 69.21254256128623, 61.0505685575167),
                     (3, 1, 42.175086517441734, 39.48325755070685, 38.67890964079505, 0.8043479099118045),
                     (4, 1, -3.3459018331096146, -2.8656900803105683, 19.55399325067639, -22.419683330986956),
                     (5, 1, -19.304744664027538, -14.75606878026929, 7.432090796212129, -22.188159576481418)],
    "step_07_q_scaled": [(3, 1, None, None, 108.72207213357629, None),
                         (4, 1, None, None, 82.92536141890392, None),
                         (5, 1, -10.625936182676089, -9.761653290844434, 60.988648641962655, -70.75030193280709),
                         (6, 1, -18.1984268019606, -17.29927418875132, 45.21483774671676, -62.51411193546808),
                         (7, 1, -27.855070438214383, -26.094847849713215, 34.4707310725023, -60.56557892221552),
                         (8, 1, -39.69731264937842, -36.003616123388085, 25.799429853050714, -61.803045976438796),
                         (9, 1, -56.38001957046735, -49.07982015368403, 18.4538864728031, -67.53370662648713),
                         (10, 1, -79.98900511645174, -66.48373518433004, 12.530112430340681, -79.01384761467072),
                         (11, 1, -121.27862804452167, -95.89197826685866, 8.036627210177569, -103.92860547703623),
                         (12, 1, -192.05959111478978, -144.0548803385822, 4.774729486345614, -148.82960982492781),
                         (13, 1, -217.1745782735752, -154.18568748518976, 2.5200009263656957, -156.70568841155546)],
}


def scale_q(state, factor):
    """state with q multiplied by about factor: F^2 -> F^2 + (factor^2 - 1) F_edge^2.

    FF' and the pressure do not change, so psi stays a solution of the Grad-Shafranov equation.
    """
    F = np.sign(state.F) * np.sqrt(state.F ** 2 + (factor ** 2 - 1) * state.F[-1] ** 2)
    return dataclasses.replace(state, F=F, q=state.q * F / state.F)


def reference_runs(readers):
    """Run name -> (state, config) of the REFERENCE and TEARING runs."""
    runs = {f"step_{step:02d}": (readers.history_state(HISTORY, step), GPECConfig()) for step in (7, 13)}
    runs.update({f"step_{step:02d}_wall": (readers.history_state(HISTORY, step), WALL) for step in (7, 13)})
    runs["step_07_q_scaled"] = (scale_q(readers.history_state(HISTORY, 7), Q_FACTOR), GPECConfig())
    runs.update({case: (readers.geqdsk_state(INPUTS / "tokamaker" / case / "equilibrium.geqdsk"), GPECConfig())
                 for case in ("case_04", "case_06")})
    return runs


@pytest.fixture(scope="module")
def results(gpec_model, gpec_readers, tmp_path_factory):
    """The results of the REFERENCE runs, with the files that the runs left in the working directory."""
    folder = tmp_path_factory.mktemp("gpec_cwd")
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.chdir(folder)
        out = {name: run_gpec(state, gpec_model, config)
               for name, (state, config) in reference_runs(gpec_readers).items()}
    return out, list(folder.iterdir())


@pytest.mark.parametrize("name", REFERENCE)
def test_reference(results, name):
    stability, count, mode_m, *values = REFERENCE[name]
    result = results[0][name]
    assert (result.stability, result.internal_crossings, result.mode_m) == (stability, count, mode_m)
    assert result.warnings == ()
    assert (result.delta_W, result.delta_W_plasma, result.beta_N, result.q0, result.psi_N_end) == pytest.approx(
        values, rel=1e-6)


@pytest.mark.parametrize("name", TEARING)
def test_tearing_reference(results, name):
    surfaces = results[0][name].rational_surfaces
    assert [(s.m, s.n) for s in surfaces] == [(m, n) for m, n, *_ in TEARING[name]]
    for s, (m, n, *values) in zip(surfaces, TEARING[name]):
        for field, value in zip(("delta_prime", "delta_prime_rs", "delta_crit", "delta_eff"), values):
            assert value is None or getattr(s, field) == pytest.approx(value, rel=1e-6), (m, n, field)


@pytest.mark.parametrize("step", [7, 13])
def test_wall_raises_delta_W(results, step):
    no_wall, wall = results[0][f"step_{step:02d}"], results[0][f"step_{step:02d}_wall"]
    assert wall.delta_W > no_wall.delta_W
    assert wall.stability == "stable"


def test_no_files_in_working_directory(results):
    assert results[1] == []
