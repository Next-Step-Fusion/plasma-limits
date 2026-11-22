"""Run prepared equilibria through the same single-state GPEC interface."""

import hashlib
import time
import tomllib
from dataclasses import replace
from pathlib import Path

from .beta_limit import estimate_limit
from .gpec_interface import GPECConfig, GPECError
from .history_io import read_geqdsk


def run_prepared_scan(
    session, data_root, datasets=("tokamaker", "nsfsim"), *, config=None, on_result=None
):
    """Return scan rows; call on_result after each solve if supplied.

    Reads existing equilibrium files but does not write anything. Complete
    baseline scans are followed by fine/core/Riccati bracket endpoint checks.
    Solver errors remain in the rows; summary gates must reject such runs.
    """
    data_root = Path(data_root)
    config = GPECConfig() if config is None else config
    if config.preset != "baseline":
        raise ValueError("Prepared scan requires the baseline preset")
    if not datasets or len(set(datasets)) != len(datasets):
        raise ValueError("Select at least one dataset without duplicates")
    metadata = {
        name: tomllib.loads((data_root / "inputs" / f"{name}.toml").read_text())
        for name in datasets
    }
    rows = []

    def evaluate(name, point, preset):
        path = data_root / point["equilibrium"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != point["sha256"]:
            raise ValueError(f"Equilibrium checksum mismatch: {path}")
        row = {
            "dataset": name,
            "point": point["id"],
            "preset": preset,
            "multiplier": point["multiplier"],
            "producer_beta_n": point["producer_beta_n"],
            "input_sha256": digest,
            "wall": config.wall,
            "n": config.n,
        }
        started = time.monotonic()
        try:
            result = session.run(read_geqdsk(path), replace(config, preset=preset))
            row.update(result.diagnostics)
            row.update(
                status="completed",
                stability=result.stability,
                screening_pass=result.stability != "inconclusive"
                and row["internal_crossings"] == 0,
                warnings=list(result.warnings),
                settings=result.settings,
                gpec_commit=result.provenance["gpec_commit"],
            )
        except GPECError as error:
            row.update(
                status="failed", screening_pass=False, error=str(error), warnings=[]
            )
        row["elapsed_s"] = time.monotonic() - started
        rows.append(row)
        if on_result is not None:
            on_result(row)

    for name, manifest in metadata.items():
        points = manifest["points"]
        if len({point["id"] for point in points}) != len(points):
            raise ValueError(f"Duplicate input points in {name}")
        for point in points:
            evaluate(name, point, "baseline")
    for name, manifest in metadata.items():
        bracket = estimate_limit([row for row in rows if row["dataset"] == name])
        if bracket["status"] == "bracketed":
            points = {point["id"]: point for point in manifest["points"]}
            for preset in ("fine", "core", "riccati"):
                for point_id in bracket["bracket_points"]:
                    evaluate(name, points[point_id], preset)
    return rows
