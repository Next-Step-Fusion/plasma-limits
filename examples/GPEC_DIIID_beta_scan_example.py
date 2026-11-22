"""Analyze prepared DIII-D scans; writing summaries/plots is optional."""

import argparse
import json
from pathlib import Path

from plasma_limits.mhd_stability import GPECConfig, GPECSession
from plasma_limits.mhd_stability.scan import run_prepared_scan
from plasma_limits.mhd_stability.scan_summary import summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "tests/data/gpec",
    )
    parser.add_argument(
        "--dataset", choices=["both", "tokamaker", "nsfsim"], default="both"
    )
    parser.add_argument("--wall", choices=["none", "ideal_conformal"], default="none")
    parser.add_argument(
        "--output", type=Path, help="Opt in to writing JSON summaries and a plot"
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Require complete scans and passing bracket checks",
    )
    args = parser.parse_args()
    datasets = ["tokamaker", "nsfsim"] if args.dataset == "both" else [args.dataset]
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
    with GPECSession() as session:
        rows = run_prepared_scan(
            session,
            args.data,
            datasets,
            config=GPECConfig(wall=args.wall),
            on_result=lambda row: print(
                f"{row['dataset']} {row['point']} {row['preset']}: {row['status']}",
                flush=True,
            ),
        )
        report = summarize(rows, datasets, args.data, config=GPECConfig(wall=args.wall))
        provenance = session.provenance
    print(json.dumps(report, indent=2))
    if args.output:
        from plasma_limits.mhd_stability.plot_scans import plot_scans

        for name, value in (
            ("results", rows),
            ("summary", report),
            ("runtime", provenance),
        ):
            (args.output / f"{name}.json").write_text(
                json.dumps(value, indent=2, allow_nan=False) + "\n"
            )
        plot_scans(rows, report, args.output / "beta_limits.png")
    if args.strict and any(
        d["convergence"]["status"] != "passed_demonstration_gate"
        for d in report["datasets"].values()
    ):
        raise SystemExit("Scan did not pass the threshold checks")


if __name__ == "__main__":
    main()
