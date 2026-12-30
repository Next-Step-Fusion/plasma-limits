"""Opt-in real GPEC checks: RUN_GPEC_INTEGRATION=1 python -m unittest discover -s tests."""

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from plasma_limits.mhd_stability import GPECConfig, GPECSession
from plasma_limits.mhd_stability.history_io import read_geqdsk, read_history

DATA = Path(__file__).resolve().parent / "data/gpec"


@unittest.skipUnless(
    os.environ.get("RUN_GPEC_INTEGRATION") == "1",
    "Set RUN_GPEC_INTEGRATION=1 for real Julia solves",
)
class GPECIntegrationTests(unittest.TestCase):
    def test_history_export_equivalence_and_wall_without_solver_files(self):
        previous = Path.cwd()
        with tempfile.TemporaryDirectory() as folder:
            try:
                os.chdir(folder)
                with GPECSession() as session:
                    for step, case, expected in (
                        (0, "case_08", "stable"),
                        (1, "case_09", "unstable"),
                    ):
                        history = read_history(
                            DATA / "simulation_history.h5", step=step
                        )
                        direct = session.run(history)
                        exported = session.run(
                            read_geqdsk(
                                DATA / "inputs/nsfsim" / case / "equilibrium.geqdsk"
                            )
                        )
                        self.assertEqual(direct.stability, expected)
                        self.assertEqual(exported.stability, expected)
                        for key in ("beta_n", "delta_w", "q0", "psi_start", "psi_end"):
                            np.testing.assert_allclose(
                                direct.diagnostics[key],
                                exported.diagnostics[key],
                                rtol=1e-3 if key == "delta_w" else 1e-5,
                                atol=1e-5,
                            )
                        wall = session.run(history, GPECConfig(wall="ideal_conformal"))
                        self.assertEqual(wall.stability, "stable")
                        self.assertGreater(
                            wall.diagnostics["delta_w"], direct.diagnostics["delta_w"]
                        )
                    internal = session.run(
                        read_geqdsk(DATA / "inputs/nsfsim/case_14/equilibrium.geqdsk")
                    )
                    self.assertGreater(internal.diagnostics["internal_crossings"], 0)
                    self.assertEqual(internal.stability, "unstable")
                self.assertEqual(
                    list(Path(folder).iterdir()),
                    [],
                    "The solver wrote files in its working directory",
                )
            finally:
                os.chdir(previous)


if __name__ == "__main__":
    unittest.main()
