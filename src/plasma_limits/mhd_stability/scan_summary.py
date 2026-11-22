"""Summarize complete prepared-equilibrium scans without an equilibrium solver."""

import tomllib
from dataclasses import asdict
from pathlib import Path

from .beta_limit import compare_estimates, estimate_limit
from .gpec_interface import GPECConfig


def summarize(rows, datasets, data_root, *, config=None):
    data_root = Path(data_root)
    config = GPECConfig() if config is None else config
    for row in rows:
        for key in ("n", "wall", "qlow"):
            actual = row.get("settings", {}).get(
                key, row.get(key, getattr(config, key))
            )
            if actual != getattr(config, key):
                raise ValueError(f"Mixed model settings: {key}")
    report = {
        "scope": f"DIII-D, n={config.n}, wall={config.wall}, qlow={config.qlow}, fixed inner start; conditional example threshold.",
        "model": asdict(config),
        "beta_definition": "GPEC normalized beta for both producers, not ordinary beta percent.",
        "datasets": {},
    }
    for name in datasets:
        metadata = tomllib.loads((data_root / "inputs" / f"{name}.toml").read_text())
        selected = [row for row in rows if row["dataset"] == name]
        baseline_rows = [row for row in selected if row["preset"] == "baseline"]
        expected = {point["id"] for point in metadata["points"]}
        present = {row["point"] for row in baseline_rows}
        keys = [(row["point"], row["preset"]) for row in selected]
        complete = present == expected and len(baseline_rows) == len(expected)
        unique = len(keys) == len(set(keys))
        baseline = estimate_limit(baseline_rows)
        checks = {
            preset: estimate_limit([row for row in selected if row["preset"] == preset])
            for preset in ["fine", "core", "riccati"]
        }
        convergence = compare_estimates(baseline, checks)
        failed = sum(row["status"] != "completed" for row in selected)
        if not complete or not unique:
            convergence = {
                "status": "incomplete_or_duplicate_scan",
                "missing_points": sorted(expected - present),
            }
        elif failed:
            convergence = {"status": "solver_failures", "count": failed}
        report["datasets"][name] = {
            "source": metadata["source"],
            "constraints": metadata["constraints"],
            "baseline_complete": complete,
            "solver_warnings": [
                {
                    "point": row["point"],
                    "preset": row["preset"],
                    "messages": row["warnings"],
                }
                for row in selected
                if row.get("warnings")
            ],
            "baseline": baseline,
            "bracket_checks": checks,
            "convergence": convergence,
            "completed": len(selected) - failed,
            "failed": failed,
        }
    return report
