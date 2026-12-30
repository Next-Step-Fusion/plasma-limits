"""Input conventions and stability classification independent of Julia startup."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np

from plasma_limits.mhd_stability import GPECConfig
from plasma_limits.mhd_stability.gpec_interface import classify_stability
from plasma_limits.mhd_stability.history_io import read_geqdsk, read_history

DATA = Path(__file__).parent / "data/gpec"


class HistoryTests(unittest.TestCase):
    def test_history_matches_independent_toolkit_export(self):
        for step, name in ((0, "case_08"), (1, "case_09")):
            state = read_history(DATA / "simulation_history.h5", step=step)
            exported = read_geqdsk(DATA / "inputs/nsfsim" / name / "equilibrium.geqdsk")
            for key in state.__dataclass_fields__:
                with self.subTest(step=step, field=key):
                    np.testing.assert_allclose(
                        getattr(state, key),
                        getattr(exported, key),
                        rtol=1e-8,
                        atol=1e-9,
                    )

    def test_snapshot_selection_and_bounds(self):
        a = read_history(DATA / "simulation_history.h5", step=-1)
        b = read_history(DATA / "simulation_history.h5", step=1)
        np.testing.assert_array_equal(a.pressure, b.pressure)
        with self.assertRaises(IndexError):
            read_history(DATA / "simulation_history.h5", step=2)

    def test_rejects_missing_equilibrium_data(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "incomplete.h5"
            with h5py.File(path, "w") as handle:
                handle.create_group("history/state")
            with self.assertRaisesRegex(ValueError, "missing equilibrium"):
                read_history(path)

    def test_read_only_arrays_and_no_input_alias(self):
        state = read_history(DATA / "simulation_history.h5")
        source = state.pressure.copy()
        copied = replace(state, pressure=source)
        source[0] = -100
        self.assertNotEqual(copied.pressure[0], source[0])
        with self.assertRaises(ValueError):
            copied.pressure[0] = 0

    def test_invalid_grid_and_nonfinite_input_rejected(self):
        state = read_history(DATA / "simulation_history.h5")
        with self.assertRaises(ValueError):
            replace(state, R=state.R[::-1])
        with self.assertRaises(ValueError):
            replace(state, psi_axis=state.psi_boundary)
        with self.assertRaises(ValueError):
            replace(state, pressure=np.full_like(state.pressure, np.nan))


class ClassificationTests(unittest.TestCase):
    def row(self, **kwargs):
        return {
            "delta_w": 1.0,
            "delta_w_imag": 0.0,
            "beta_n": 2.2,
            "plasma_asymmetry": 1e-8,
            "vacuum_asymmetry": 1e-8,
            "imaginary_energy_fraction": 0.0,
            "internal_crossings": 0,
        } | kwargs

    def test_energy_sign_is_not_enough(self):
        self.assertEqual(classify_stability(self.row()), "stable")
        self.assertEqual(classify_stability(self.row(delta_w=-1)), "unstable")
        self.assertEqual(classify_stability(self.row(internal_crossings=1)), "unstable")

    def test_failed_diagnostics_never_become_stable(self):
        for change in (
            {"delta_w": float("nan")},
            {"plasma_asymmetry": 0.1},
            {"internal_crossings": -1},
            {"delta_w": 0},
            {"imaginary_energy_fraction": 0.1},
        ):
            self.assertEqual(classify_stability(self.row(**change)), "inconclusive")

    def test_wall_is_explicitly_ideal(self):
        self.assertEqual(GPECConfig(wall="ideal_conformal").standoff_fraction, 0.5)
        with self.assertRaises(ValueError):
            GPECConfig(wall="resistive")
        with self.assertRaises(ValueError):
            GPECConfig(n=0)


if __name__ == "__main__":
    unittest.main()
