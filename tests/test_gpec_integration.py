"""GPEC runs on the DIII-D data of tests/data/gpec/ against stored reference values."""
from pathlib import Path

import pytest

from plasma_limits.mhd_stability.GPEC_interface import GPECConfig, run_gpec

pytestmark = pytest.mark.integration

DATA = Path(__file__).parent / "data" / "gpec"
HISTORY = DATA / "simulation_history.h5"
WALL = GPECConfig(wall="ideal_conformal")
# GPEC v2.0.1-137-gd2b960296, Julia 1.11.9, 1 thread. n = 1, GPECConfig() and WALL.
# Run -> (stability, internal_crossings, crossings, mode_m, delta_W, delta_W_plasma, beta_N, q0, psi_N_end)
REFERENCE = {
    "history_0": ("stable", 0, (), 6, 0.5962116275844053, -6.103808903896039, 2.2407092838920857, 1.036989051373912,
                  0.983194265866596),
    "history_1": ("unstable", 0, (), 6, -1.623537546923172, -12.487233309750579, 2.2969805782675863,
                  1.0359416740950913, 0.983194306007334),
    "case_08": ("stable", 0, (), 6, 0.5965585462843705, -6.102384911155922, 2.2407097783498022, 1.036988867880797,
                0.9831942653747039),
    "case_09": ("unstable", 0, (), 6, -1.6227288934037127, -12.48543432230341, 2.2969810416718683,
                1.0359414892652568, 0.9831943053288483),
    "case_14": ("unstable", 1, ((0.838, 2.964544835416979),), 5, 2.189552660803114, 1.5474500327329483,
                2.581241645334368, 1.0306223907435468, 0.9831946161931324),
    "history_0_wall": ("stable", 0, (), 5, 1.6037325734391865, -1.4582296662517096, 2.2407092838920857,
                       1.036989051373912, 0.983194265866596),
    "history_1_wall": ("stable", 0, (), 6, 0.6173073842043961, -7.594254144201923, 2.2969805782675863,
                       1.0359416740950913, 0.983194306007334),
}


@pytest.fixture(scope="module")
def results(gpec_model, gpec_readers, tmp_path_factory):
    """The results of the REFERENCE runs, with the files that the runs left in the working directory."""
    folder = tmp_path_factory.mktemp("gpec_cwd")
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.chdir(folder)
        runs = {f"history_{step}": (gpec_readers.history_state(HISTORY, step), GPECConfig()) for step in (0, 1)}
        runs.update({case: (gpec_readers.geqdsk_state(DATA / f"{case}.geqdsk"), GPECConfig())
                     for case in ("case_08", "case_09", "case_14")})
        runs.update({f"history_{step}_wall": (gpec_readers.history_state(HISTORY, step), WALL) for step in (0, 1)})
        out = {name: run_gpec(state, gpec_model, config) for name, (state, config) in runs.items()}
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
