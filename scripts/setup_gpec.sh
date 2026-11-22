#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
julia --startup-file=no --project=src/plasma_limits/mhd_stability/environment -e '
    using Pkg
    expected = strip(read("src/plasma_limits/mhd_stability/GPEC_COMMIT", String))
    actual = strip(read(`git -C dependencies/GPEC rev-parse HEAD`, String))
    actual == expected || error("Initialize the pinned submodule with git submodule update --init --recursive")
    Pkg.instantiate()
    Pkg.precompile()
'
