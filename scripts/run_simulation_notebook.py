#!/usr/bin/env python3
"""Execute the canonical simulation notebook's code cells without saving outputs."""
import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-sims", type=int, help="Replications per setting (notebook default: 10,000).")
    parser.add_argument("--density", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--counterfactuals", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--table-one", action="store_true", help="Run Table 1 and its Figure 6 only.")
    parser.add_argument("--reporting-audit-only", action="store_true",
                        help="Export Table 1 bound and exact-support diagnostics from an existing run, without refitting.")
    parser.add_argument("--grid-audit", action=argparse.BooleanOptionalAction, default=None,
                        help="Refit paired diagnostic samples to check numerical resolution (default: off).")
    parser.add_argument("--stage", choices=("all", "compute", "analyze"))
    parser.add_argument("--run-id")
    args = parser.parse_args()
    if args.reporting_audit_only and (not args.run_id or args.n_sims is not None or args.stage
                                   or args.table_one or any(getattr(args, name) is not None
                                                           for name in ('density', 'counterfactuals', 'grid_audit'))):
        parser.error('--reporting-audit-only requires --run-id and excludes simulation overrides.')
    if args.table_one:
        if args.density is False or args.counterfactuals or args.grid_audit:
            parser.error("--table-one requires density and excludes counterfactuals and the grid audit.")
        os.environ["AUCTIONS_TABLE_ONE_ONLY"] = "1"
    if args.n_sims is not None:
        os.environ["AUCTIONS_N_SIMS"] = str(args.n_sims)
    for name in ("density", "counterfactuals", "grid_audit"):
        value = getattr(args, name)
        if value is not None:
            os.environ[f"AUCTIONS_RUN_{name.upper()}"] = str(int(value))
    if args.stage:
        os.environ["AUCTIONS_STAGE"] = args.stage
    if args.run_id:
        os.environ["AUCTIONS_RUN_ID"] = args.run_id
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    notebook = root/"simulation"/"simulation.ipynb"
    scope = {"__name__": "__main__"}
    if args.reporting_audit_only:
        if not __import__('re').fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', args.run_id):
            parser.error('A simple run ID is required.')
        scope.update(RUN_DENSITY=True, EXECUTION_STAGE='analyze',
                     RAW_BATCH_ROOT=root/'outputs/simulation_runtime/raw/runs'/args.run_id,
                     ANALYSIS_ROOT=root/'outputs/runs'/args.run_id/'analysis')
    for cell in json.loads(notebook.read_text())["cells"]:
        if cell["cell_type"] == "code" and (not args.reporting_audit_only
                                            or cell['id'] in {'setup-imports', 'reporting-audit'}):
            print(f"Executing {cell['id']}", flush=True)
            exec(compile("".join(cell["source"]), f"simulation.ipynb:{cell['id']}", "exec"), scope)


if __name__ == "__main__":
    main()
