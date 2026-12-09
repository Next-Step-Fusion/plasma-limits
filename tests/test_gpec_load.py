"""load_gpec: the errors before Julia starts (fast) and a real load (slow)."""
import subprocess
import sys
from types import SimpleNamespace

import pytest

from plasma_limits.mhd_stability import GPEC_interface
from plasma_limits.mhd_stability.GPEC_interface import GPECModel, load_gpec


def test_no_submodule_raises_before_juliapkg_import(monkeypatch):
    monkeypatch.setattr(GPEC_interface, "GPEC_ROOT", None)
    monkeypatch.setitem(sys.modules, "juliapkg", None)  # an import of juliapkg now raises ImportError
    with pytest.raises(RuntimeError, match="git submodule update --init dependencies/GPEC"):
        load_gpec()


def test_first_load_after_julia_start_raises(monkeypatch, tmp_path):
    added = []

    def resolve(dry_run=False):
        assert dry_run, "load_gpec must not resolve while Julia runs"
        return False

    juliapkg = SimpleNamespace(add=lambda *args, **kwargs: added.append((args, kwargs)), resolve=resolve)
    monkeypatch.setattr(GPEC_interface, "GPEC_ROOT", tmp_path)
    monkeypatch.setitem(sys.modules, "juliapkg", juliapkg)
    monkeypatch.setitem(sys.modules, "juliacall", SimpleNamespace())
    with pytest.raises(RuntimeError, match="new process before Julia starts"):
        load_gpec()
    assert added == [(("GeneralizedPerturbedEquilibrium", "462872dd-e066-4d2e-b993-6468b5239634"),
                      {"path": str(tmp_path), "dev": True})]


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
