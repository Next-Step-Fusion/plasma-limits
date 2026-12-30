"""load_gpec: the errors before Julia starts (fast) and a real load (slow)."""
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from filelock import FileLock, Timeout

from plasma_limits.mhd_stability import GPEC_interface
from plasma_limits.mhd_stability.GPEC_interface import GPECModel, _warm_up_state, load_gpec

CASE_08 = Path(__file__).parent / "data" / "gpec" / "case_08.geqdsk"
HISTORY = CASE_08.with_name("simulation_history.h5")


def test_no_submodule_raises_before_juliapkg_import(monkeypatch):
    monkeypatch.setattr(GPEC_interface, "GPEC_ROOT", None)
    monkeypatch.setitem(sys.modules, "juliapkg", None)  # an import of juliapkg now raises ImportError
    with pytest.raises(RuntimeError, match="git submodule update --init dependencies/GPEC"):
        load_gpec()


GPEC_PACKAGE = "GeneralizedPerturbedEquilibrium"
GPEC_UUID = "462872dd-e066-4d2e-b993-6468b5239634"


def _entry(path):
    return {"uuid": GPEC_UUID, "dev": True, "path": str(path)}


@pytest.fixture
def fake_juliapkg(monkeypatch, tmp_path):
    """Factory: a juliapkg with the given packages and a project folder that does not exist; GPEC_ROOT is tmp_path."""
    def make(packages):
        project = tmp_path / "venv" / "julia_env"

        def add(*args, **kwargs):
            with pytest.raises(Timeout):
                FileLock(project / "lock.pid").acquire(timeout=0)
            fake.added.append((args, kwargs))

        def resolve(dry_run=False):
            assert dry_run, "load_gpec must not resolve while Julia runs"
            assert not fake.state.STATE["resolved"], "load_gpec must compare the project with its files"
            with FileLock(project / "lock.pid").acquire(timeout=0):
                return False

        fake = SimpleNamespace(added=[], add=add, resolve=resolve,
                               state=SimpleNamespace(STATE={"project": str(project), "resolved": True}),
                               deps=SimpleNamespace(load_cur_deps=lambda: {"packages": packages} if packages else {}))
        monkeypatch.setattr(GPEC_interface, "GPEC_ROOT", tmp_path)
        monkeypatch.setitem(sys.modules, "juliapkg", fake)
        return fake
    return make


@pytest.mark.parametrize("registered_path, adds", [("same", 0), ("other", 1), (None, 1)])
def test_add_only_if_gpec_is_not_registered(fake_juliapkg, tmp_path, registered_path, adds):
    packages = {"EPEDNN": {"uuid": "e64856f0-3bb8-4376-b4b7-c03396503991"}}
    if registered_path is not None:
        packages[GPEC_PACKAGE] = _entry(tmp_path if registered_path == "same" else tmp_path / registered_path)
    juliapkg = fake_juliapkg(packages)
    GPEC_interface._register_gpec()
    assert juliapkg.added == adds * [((GPEC_PACKAGE, GPEC_UUID), {"path": str(tmp_path), "dev": True})]


def test_first_load_after_julia_start_raises(monkeypatch, fake_juliapkg, tmp_path):
    juliapkg = fake_juliapkg({})
    monkeypatch.setitem(sys.modules, "juliacall", SimpleNamespace())
    with pytest.raises(RuntimeError, match="new process before Julia starts"):
        load_gpec()
    assert juliapkg.added == [((GPEC_PACKAGE, GPEC_UUID), {"path": str(tmp_path), "dev": True})]


def test_processes_at_the_same_moment_register_once(tmp_path):
    """Four processes on an empty temporary Julia project: one adds GPEC, and all then read the full entry."""
    code = """
        import os, sys
        import juliapkg
        from plasma_limits.mhd_stability import GPEC_interface
        assert juliapkg.state.STATE["project"] == os.environ["PYTHON_JULIAPKG_PROJECT"]
        add, added = juliapkg.add, []
        juliapkg.add = lambda *args, **kwargs: (added.append(args), add(*args, **kwargs))
        print("ready", flush=True)
        sys.stdin.readline()
        GPEC_interface._register_gpec()
        print(len(added), juliapkg.deps.load_cur_deps()["packages"]["GeneralizedPerturbedEquilibrium"]["path"])
    """
    env = {**os.environ, "PYTHON_JULIAPKG_PROJECT": str(tmp_path / "julia_env")}
    processes = [subprocess.Popen([sys.executable, "-c", textwrap.dedent(code)], env=env, text=True,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE) for _ in range(4)]
    assert [process.stdout.readline() for process in processes] == 4 * ["ready\n"]
    for process in processes:
        process.stdin.write("\n")
        process.stdin.flush()
    out = [process.communicate(timeout=60)[0].split(maxsplit=1) for process in processes]
    assert sorted(added for added, _ in out) == ["0", "0", "0", "1"]
    assert {path.strip() for _, path in out} == {str(GPEC_interface.GPEC_ROOT)}


def test_warm_up_state_is_case_08(gpec_readers):
    state, expected = _warm_up_state(), gpec_readers.geqdsk_state(CASE_08)
    for name in ("R", "Z", "psi", "F", "q", "pressure"):
        np.testing.assert_array_equal(getattr(state, name), getattr(expected, name), err_msg=name)
    for name in ("psi_axis", "psi_boundary", "Ip"):
        assert getattr(state, name) == getattr(expected, name)
        assert type(getattr(state, name)) is float
    history = gpec_readers.history_state(HISTORY, 0)  # the warm-up also compiles the Delta_crit path
    for name in ("psi_N_kinetic", "ne", "Te", "Ti", "omega_E", "Z_eff"):
        np.testing.assert_array_equal(getattr(state, name), getattr(history, name), err_msg=name)


@pytest.mark.slow
def test_load_gpec():
    model = load_gpec()
    assert isinstance(model, GPECModel)
    revision = subprocess.run(["git", "-C", str(GPEC_interface.GPEC_ROOT), "describe", "--always", "--tags",
                               "--dirty"], capture_output=True, text=True, check=True).stdout.strip()
    assert model.provenance == {"gpec_revision": revision,
                                "julia_version": model.provenance["julia_version"],
                                "julia_threads": model.provenance["julia_threads"]}
    assert model.provenance["julia_version"].startswith("1.11")
    assert model.provenance["julia_threads"] >= 1
    assert hasattr(model.gpec, "PlasmaEquilibrium")
