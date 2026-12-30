"""Evaluate one DIII-D history state, with no pressure scan or output files."""

import argparse
import json
from pathlib import Path

from plasma_limits.mhd_stability import GPECConfig, GPECSession
from plasma_limits.mhd_stability.history_io import read_history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "history",
        type=Path,
        nargs="?",
        default=Path(__file__).resolve().parents[1]
        / "tests/data/gpec/simulation_history.h5",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=0,
        help="Time index; bundled states 0/1 straddle the no-wall threshold",
    )
    parser.add_argument("--n", type=int, default=1)
    parser.add_argument("--wall", choices=["none", "ideal_conformal"], default="none")
    parser.add_argument(
        "--standoff",
        type=float,
        default=0.5,
        help="Ideal-wall distance in units of plasma minor radius",
    )
    args = parser.parse_args()
    state = read_history(args.history, step=args.step)
    with GPECSession() as session:
        result = session.run(
            state, GPECConfig(n=args.n, wall=args.wall, standoff_fraction=args.standoff)
        )
    print(json.dumps(result.as_dict(), indent=2))
    if result.stability == "inconclusive":
        raise SystemExit("No validated stability verdict; inspect diagnostics")


if __name__ == "__main__":
    main()
