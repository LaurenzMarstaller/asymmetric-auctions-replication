# Replication project guide

This is the author-requested independent replication project. These instructions
apply to this repository; the research project's notebook paths do not apply here.

- Shared code: `src/heterogeneous_auctions/`.
- Simulation notebook: `simulation/simulation.ipynb`.
- Empirical notebook: `empirical/empirical.ipynb`, preparation followed by analysis.
- Full command: `python replicate.py --run-id NAME`.
- Empirical runtime data/results: `empirical/data/` and `empirical/output/`.
- Simulation results, paper checks and execution logs: `outputs/`.

Keep one implementation in this folder's `src/`; do not import the research
project or add copies of the old notebooks. Preserve scientific calculations
when changing packaging. Do not commit generated outputs, raw data, environments
or notebook execution outputs. Add tests for behavior changes. For changes to
simulation execution, run `python -m pytest -q` and
`bash scripts/smoke_test_sim.sh`. A small pilot is sufficient for routine checks;
do not describe it as reproduction of production results. Update the README
when entrypoints or paths change. Fail loudly on invalid inputs.
