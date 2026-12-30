# Project description
This project is dedicated for tokamak plasma limits for advanced scenario development

# Project structure
- src/plasma_limits/ - the installable package `plasma_limits` (src layout)
- examples/ - directory with examples on how to calculate different limits
- src/plasma_limits/density_limit - everything about density limit
- src/plasma_limits/density_limit/metrics.py - the main file with structure and classes
- src/plasma_limits/pedestal_prediction - pedestal prediction; ESCAPE_interface.py is the in-memory interface to ESCAPE
- src/plasma_limits/mhd_stability - ideal MHD stability; GPEC_interface.py is the in-memory interface to GPEC, GPEC_bridge.jl its Julia side, warm_up_state.npz the equilibrium of the warm-up run in load_gpec
- src/plasma_limits/_common.py - helpers shared by the two interfaces (uniform-grid check, read-only copies, pickling)
- examples/DIIID - DIII-D input data of the GPEC examples (prepared NSFsim and TokaMaker equilibrium families, TokaMaker inputs of shot 147131)
- dependencies/ESCAPE - ESCAPE pedestal model (git submodule, upstream jlabbate15/ESCAPE)
- dependencies/GPEC - GPEC ideal MHD code, Julia package (git submodule, upstream OpenFUSIONToolkit/GPEC); do not change its files
- tests/ - pytest tests; tests/data/ holds the reference data of ESCAPE; the GPEC tests use the data in examples/DIIID; markers `slow` and `integration` select the runs with Julia
- docs/ - user docs of the interfaces (escape.md, gpec.md)
- TASK.md - plan, decisions and task progress. Local only, do not commit

# RULES

- Code comments/docstrings state the current behavior or invariant, not how it was decided or how it evolved — no "changed from X to Y", no task numbers, no walking through alternatives considered. If the current state is obvious from the code, don't comment at all. Reasoning, decisions, and history belong in `TASKS.md`/`docs/`, not in source. Keep comments short; rewrite them when the code they describe changes so they never go stale.
- Use ASD-STE100 Simplified Technical English (STE) for comment writing and explanations
- DO NOT "git push" CHANGES! This is work for user after review
- DO NOT create pull requests!
- DO NOT mergre, or rebaise branches!