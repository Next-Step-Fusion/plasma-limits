"""GPEC runs on the DIII-D data of tests/data/gpec/ against stored reference values."""
import dataclasses
from pathlib import Path

import numpy as np
import pytest

from plasma_limits.mhd_stability.GPEC_interface import GPECConfig, run_gpec

pytestmark = pytest.mark.integration

DATA = Path(__file__).parent / "data" / "gpec"
HISTORY = DATA / "simulation_history.h5"
WALL = GPECConfig(wall="ideal_conformal")
Q_FACTOR = 2.3  # history step 0: q95 4.36 -> 10.0, 11 rational surfaces (3/1 ... 13/1), no 2/1
# GPEC v2.0.1-137-gd2b960296, Julia 1.11.9, 1 thread, Ubuntu 24.04, Intel Xeon E-2174G. n = 1, GPECConfig() and WALL.
# Delta' changes much with very small changes of the input, so another machine can need new TEARING values.
# Run -> (stability, internal_crossings, crossings, mode_m, delta_W, delta_W_plasma, beta_N, q0, psi_N_end)
REFERENCE = {
    "history_0": ("stable", 0, (), 6, 0.5962115970169927, -6.103809000459207, 2.2407092838920857, 1.036989051373912,
                  0.983194265866596),
    "history_1": ("unstable", 0, (), 6, -1.623537520631848, -12.487233258400082, 2.2969805782675863,
                  1.0359416740950913, 0.983194306007334),
    "case_08": ("stable", 0, (), 6, 0.5965585390017871, -6.102384928461676, 2.2407097783498022, 1.036988867880797,
                0.9831942653747039),
    "case_09": ("unstable", 0, (), 6, -1.6227288822804957, -12.485434288070453, 2.2969810416718683,
                1.0359414892652568, 0.9831943053288483),
    "case_14": ("unstable", 1, ((0.838, 2.964544835416979),), 5, 2.189552657318809, 1.5474500288813984,
                2.581241645334368, 1.0306223907435468, 0.9831946161931324),
    "history_0_wall": ("stable", 0, (), 5, 1.6037325597022616, -1.458229740310897, 2.2407092838920857,
                       1.036989051373912, 0.983194265866596),
    "history_1_wall": ("stable", 0, (), 6, 0.6173074010662586, -7.594254062589175, 2.2969805782675863,
                       1.0359416740950913, 0.983194306007334),
    "history_0_q_scaled": ("stable", 0, (), 13, 0.8213098194639511, 0.5589154719669897, 0.9742211933265551,
                           2.387435443423292, 0.9916185468175991),
}
# Run -> one (m, n, delta_prime, delta_prime_rs, delta_crit, delta_eff) per rational surface, core to edge.
# history_1 is ideal unstable: its Delta' values have no physical meaning, they only catch numerical changes.
TEARING = {
    "history_0": [(2, 1, 358.7932643280092, 315.3733992010571, 27.664372464313928, 287.70902673674317),
                  (3, 1, 137.65936991472097, 129.31855517481574, 23.372445531316302, 105.94610964349944),
                  (4, 1, 36.66357372494329, 31.73032062796874, 12.269560382031612, 19.46076024593713),
                  (5, 1, 26.229266668522087, 20.117631921862216, 4.783496199858114, 15.334135722004103)],
    "history_1": [(2, 1, -209.73504590389894, -184.41478725765475, 27.704305550714288, -212.11909280836903),
                  (3, 1, -85.85914809424048, -80.65310071045343, 23.86582307094816, -104.51892378140158),
                  (4, 1, -57.8097566457115, -50.02716673481508, 12.582903934946524, -62.610070669761605),
                  (5, 1, -91.23786828210027, -69.97507568146878, 4.91217403094167, -74.88724971241045)],
    "history_0_wall": [(2, 1, 96.9970329668995, 85.25880232584976, 27.664372464313928, 57.59442986153583),
                       (3, 1, 28.827557246688173, 27.08088853428892, 23.372445531316302, 3.7084430029726185),
                       (4, 1, -11.356790071360678, -9.82868154021894, 12.269560382031612, -22.09824192225055),
                       (5, 1, -35.84852372623255, -27.49552301178106, 4.783496199858114, -32.279019211639174)],
    "history_1_wall": [(2, 1, 467.3359877676048, 410.91686127409696, 27.704305550714288, 383.21255572338265),
                       (3, 1, 154.55314885936372, 145.18185838962614, 23.86582307094816, 121.31603531867799),
                       (4, 1, 36.084907025589416, 31.227006739413056, 12.582903934946524, 18.644102804466534),
                       (5, 1, 17.94035831200563, 13.759395679365635, 4.91217403094167, 8.847221648423965)],
    "history_0_q_scaled": [(3, 1, 9.727381943159799, 4.09685267153933, 26.21313958482797, -22.11628691328864),
                           (4, 1, 8.669409397977745, 6.747435129159776, 37.218939771665354, -30.47150464250558),
                           (5, 1, -4.8359127357254295, -4.398926870226212, 36.211508723119984, -40.610435593346196),
                           (6, 1, -14.409294716091182, -13.611932746536754, 31.283054991870436, -44.89498773840719),
                           (7, 1, -24.924916764062985, -23.35715986369457, 25.225171366858014, -48.58233123055258),
                           (8, 1, -38.13653853269014, -34.69787117710596, 19.355971221330833, -54.05384239843679),
                           (9, 1, -57.58915470359629, -50.288132855148156, 14.06999196275078, -64.35812481789894),
                           (10, 1, -88.35619919739204, -73.51953638456166, 9.674718102182021, -83.19425448674369),
                           (11, 1, -146.87663554158476, -115.8591911451691, 6.374166086038231, -122.23335723120734),
                           (12, 1, -253.34621305663862, -188.76272595424413, 3.955618864114517, -192.71834481835864),
                           (13, 1, -313.5437582116914, -220.02462647047088, 2.3308279895030166, -222.35545445997388)],
}


def scale_q(state, factor):
    """state with q multiplied by about factor: F^2 -> F^2 + (factor^2 - 1) F_edge^2.

    FF' and the pressure do not change, so psi stays a solution of the Grad-Shafranov equation.
    """
    F = np.sign(state.F) * np.sqrt(state.F ** 2 + (factor ** 2 - 1) * state.F[-1] ** 2)
    return dataclasses.replace(state, F=F, q=state.q * F / state.F)


def reference_runs(readers):
    """Run name -> (state, config) of the REFERENCE and TEARING runs."""
    runs = {f"history_{step}": (readers.history_state(HISTORY, step), GPECConfig()) for step in (0, 1)}
    runs.update({case: (readers.geqdsk_state(DATA / f"{case}.geqdsk"), GPECConfig())
                 for case in ("case_08", "case_09", "case_14")})
    runs.update({f"history_{step}_wall": (readers.history_state(HISTORY, step), WALL) for step in (0, 1)})
    runs["history_0_q_scaled"] = (scale_q(readers.history_state(HISTORY, 0), Q_FACTOR), GPECConfig())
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
    stability, count, crossings, mode_m, *values = REFERENCE[name]
    result = results[0][name]
    assert (result.stability, result.internal_crossings, result.mode_m) == (stability, count, mode_m)
    assert [psi_N for psi_N, _ in result.crossings] == [psi_N for psi_N, _ in crossings]
    assert [q for _, q in result.crossings] == pytest.approx([q for _, q in crossings], rel=1e-6)
    assert (result.delta_W, result.delta_W_plasma, result.beta_N, result.q0, result.psi_N_end) == pytest.approx(
        values, rel=1e-6)


@pytest.mark.parametrize("name", TEARING)
def test_tearing_reference(results, name):
    surfaces = results[0][name].rational_surfaces
    assert [(s.m, s.n) for s in surfaces] == [(m, n) for m, n, *_ in TEARING[name]]
    for s, (m, n, *values) in zip(surfaces, TEARING[name]):
        assert (s.delta_prime, s.delta_prime_rs, s.delta_crit, s.delta_eff) == pytest.approx(values, rel=1e-6), (m, n)


@pytest.mark.parametrize("step, case", [(0, "case_08"), (1, "case_09")])
def test_history_equals_geqdsk(results, step, case):
    history, gfile = results[0][f"history_{step}"], results[0][case]
    assert history.stability == gfile.stability
    assert history.delta_W == pytest.approx(gfile.delta_W, rel=1e-3)
    for name in ("beta_N", "q0", "psi_N_start", "psi_N_end"):
        assert getattr(history, name) == pytest.approx(getattr(gfile, name), rel=1e-5), name


@pytest.mark.parametrize("step", [0, 1])
def test_wall_raises_delta_W(results, step):
    no_wall, wall = results[0][f"history_{step}"], results[0][f"history_{step}_wall"]
    assert wall.delta_W > no_wall.delta_W
    assert wall.stability == "stable"


def test_internal_crossing_is_unstable_with_positive_delta_W(results):
    result = results[0]["case_14"]
    assert result.internal_crossings > 0 and result.delta_W > 0
    assert result.stability == "unstable"


def test_no_files_in_working_directory(results):
    assert results[1] == []
