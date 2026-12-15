#!/usr/bin/env python3
"""Reproduce the paper through its canonical empirical and simulation notebooks.

The default rebuilds the TED sample, estimates empirical results, runs all
10,000-replication simulation settings and the numerical audit, then assembles
and checks manuscript results. ``--pilot`` uses 20 replications and does not
claim to reproduce the reported Monte Carlo numbers. No scientific design or
estimator is defined by this launcher.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import distributions
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent


def environment_record(environment):
    """Record the actual interpreter, installed versions and numerical backend."""
    import contextlib
    import io
    import numpy as np
    import psutil

    config = io.StringIO()
    with contextlib.redirect_stdout(config):
        np.show_config()
    try:
        memory = psutil.virtual_memory().total
    except (OSError, PermissionError):
        memory = None
    tex = {}
    for name in ("latexmk", "pdflatex", "bibtex"):
        try:
            result = subprocess.run([name, "--version"], capture_output=True, text=True, timeout=10, check=True)
            tex[name] = result.stdout.splitlines()[:3]
        except (OSError, subprocess.SubprocessError):
            tex[name] = None
    return {
        "python": platform.python_version(), "python_build": sys.version,
        "implementation": platform.python_implementation(), "os": platform.platform(),
        "machine": platform.machine(), "logical_cpus": os.cpu_count(), "physical_memory_bytes": memory,
        "packages": dict(sorted((d.metadata["Name"], d.version) for d in distributions() if d.metadata["Name"])),
        "numpy_configuration": config.getvalue(),
        "tex_tools": tex,
        "thread_limits": {key: environment[key] for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
        "note": "Installed versions describe this execution, not a guarantee of identical floating-point results on other platforms.",
    }


def verify_source_archives(*, require_all):
    """Check documented official inputs; downloading belongs to exploration."""
    sources = json.loads((ROOT / "empirical/data-sources.json").read_text())
    verified = []
    for source in sources["archives"]:
        path = ROOT / "empirical/data" / source["filename"]
        if not path.exists() and not require_all:
            continue
        if not path.is_file():
            raise FileNotFoundError(f"Missing documented TED archive: {path}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        if path.stat().st_size != source["bytes"] or digest.hexdigest() != source["sha256"]:
            raise ValueError(f"TED source archive differs from data-sources.json: {path.name}")
        verified.append({"path": str(path.relative_to(ROOT)), "sha256": digest.hexdigest(),
                         "bytes": path.stat().st_size})
    return verified


def execute_empirical_notebook():
    """Run unchanged code cells in order, without opening a Jupyter kernel."""
    from IPython.terminal.interactiveshell import TerminalInteractiveShell
    from IPython.display import display

    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "src"))
    import heterogeneous_auctions

    if not Path(heterogeneous_auctions.__file__).resolve().is_relative_to(ROOT / "src"):
        raise RuntimeError("The imported package must come from this replication checkout.")
    # The base InteractiveShell cannot execute %matplotlib inline: its GUI
    # hook is abstract. The terminal implementation handles the non-GUI inline
    # backend without starting an interactive loop or opening kernel ports.
    shell = TerminalInteractiveShell.instance(simple_prompt=True)
    namespace = {"__name__": "__main__", "get_ipython": lambda: shell, "display": display}
    notebook = ROOT / "empirical" / "empirical.ipynb"
    for cell in json.loads(notebook.read_text())["cells"]:
        if cell["cell_type"] == "code":
            print(f"Executing {notebook.name}:{cell['id']}", flush=True)
            exec(compile("".join(cell["source"]), f"{notebook.name}:{cell['id']}", "exec"), namespace)


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--pilot", action="store_true", help="20-replication workflow check; not paper results.")
    result.add_argument("--run-id", help="Stable checkpoint ID; defaults to replication-full or replication-pilot.")
    result.add_argument("--workers", type=int, default=1 if sys.platform == "win32" else 3,
                        help="Simulation workers (default: 3; 1 on Windows).")
    result.add_argument("--section", choices=("all", "empirical", "simulations", "assemble"), default="all",
                        help="Run all stages, or explicitly rerun one section from documented inputs.")
    result.add_argument("--simulation-stage", choices=("all", "compute", "analyze"), default="all",
                        help="Compute and analyze, save fits only, or analyze this run's existing fits.")
    result.add_argument("--skip-assembly", action="store_true",
                        help="Stop after numerical stages; manuscript verification remains outstanding.")
    result.add_argument("--_notebook", action="store_true", help=argparse.SUPPRESS)
    return result


def stage_commands(args, run_id):
    """Orchestration only: delegate all calculations to existing entrypoints."""
    commands = []
    if args.section in {"all", "empirical"}:
        commands.append(("empirical", [sys.executable, "-u", str(Path(__file__).resolve()), "--_notebook"]))
    if args.section in {"all", "simulations"}:
        audit = not args.pilot and args.simulation_stage != "compute"
        commands.append(("simulations", [
            sys.executable, "-u", str(ROOT / "scripts/run_simulation_notebook.py"),
            "--n-sims", str(20 if args.pilot else 10_000), "--density", "--counterfactuals",
            "--grid-audit" if audit else "--no-grid-audit",
            "--stage", args.simulation_stage, "--run-id", run_id,
        ]))
    if args.section == "assemble" or (args.section == "all" and not args.skip_assembly):
        commands.append(("assemble", [
            sys.executable, "-u", "-m", "heterogeneous_auctions.replication_reporting",
            "--build-pdf",
            "--analysis-root", str(ROOT / "outputs/runs" / run_id / "analysis"),
            "--empirical-output", str(ROOT / "empirical/output"),
            "--manuscript-dir", str(ROOT / "paper/manuscript"),
            "--output-dir", str(ROOT / "outputs/replication" / run_id / "manuscript"),
            *(["--pilot"] if args.pilot else []),
        ]))
    return commands


def run_stage(command, environment, log):
    """Keep a stage log and propagate any notebook/verification failure."""
    with log.open("w") as stream:
        with subprocess.Popen(command, cwd=ROOT, env=environment, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                stream.write(line)
                stream.flush()
            return_code = process.wait()
    if return_code:
        raise subprocess.CalledProcessError(return_code, command)


def main(argv=None):
    argument_parser = parser()
    args = argument_parser.parse_args(argv)
    if args._notebook:
        execute_empirical_notebook()
        return
    run_id = args.run_id or ("replication-pilot" if args.pilot else "replication-full")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", run_id):
        argument_parser.error("--run-id must be a simple name containing only letters, digits, dot, dash or underscore.")
    if args.workers < 1:
        argument_parser.error("--workers must be positive.")
    if args.simulation_stage == "compute" and args.section == "all" and not args.skip_assembly:
        argument_parser.error("Compute-only execution requires --skip-assembly; analyze the saved fits before assembly.")
    if args.section == "assemble" and args.skip_assembly:
        argument_parser.error("--section assemble cannot be combined with --skip-assembly.")
    if args.section in {"empirical", "assemble"} and args.simulation_stage != "all":
        argument_parser.error("--simulation-stage applies only to all or simulations.")
    commands = stage_commands(args, run_id)
    assembly_requested = any(name == "assemble" for name, _ in commands)
    if assembly_requested and shutil.which("latexmk") is None:
        argument_parser.error(
            "Building the manuscript requires latexmk on PATH. Install a TeX distribution providing latexmk, "
            "or use --skip-assembly for numerical stages and assemble after installing TeX."
        )

    output = ROOT / "outputs/replication" / run_id
    output.mkdir(parents=True, exist_ok=True)
    (output / "cache").mkdir(exist_ok=True)
    environment = {key: value for key, value in os.environ.items() if not key.startswith("AUCTIONS_")}
    environment.update({
        "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1",
        "MPLBACKEND": "Agg", "MPLCONFIGDIR": str(output / "matplotlib"),
        "XDG_CACHE_HOME": str(output / "cache"), "IPYTHONDIR": str(output / "ipython"),
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "AUCTIONS_N_JOBS": str(args.workers), "AUCTIONS_SEED_START": "1",
        "AUCTIONS_RAW_ROOT": str(ROOT / "outputs/simulation_runtime/raw"),
    })
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    log_dir = output / "logs" / stamp
    log_dir.mkdir(parents=True)
    environment_path = log_dir / "environment.json"
    environment_path.write_text(json.dumps(environment_record(environment), indent=2) + "\n")
    manifest_path = log_dir / "workflow.json"
    manifest = {
        "schema_version": 1, "started_utc": stamp, "status": "running",
        "run_id": run_id, "mode": "pilot" if args.pilot else "full", "section": args.section,
        "simulation_stage": args.simulation_stage, "n_sims": 20 if args.pilot else 10_000,
        "seed_start": 1, "workers": args.workers, "python": sys.version,
        "python_executable": sys.executable, "checkout": str(ROOT), "stages": [],
        "paper_verification_requested": assembly_requested,
        "environment_record": str(environment_path.relative_to(ROOT)),
    }

    def save():
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    save()
    print(f"{'PILOT: workflow check only' if args.pilot else 'FULL paper replication'}; run ID: {run_id}", flush=True)
    print(f"Execution record: {manifest_path.relative_to(ROOT)}", flush=True)
    try:
        if args.section in {"all", "empirical"}:
            manifest["existing_raw_inputs"] = verify_source_archives(require_all=False)
            save()
        for number, (name, command) in enumerate(commands, start=1):
            log = log_dir / f"{number:02d}-{name}.log"
            record = {"name": name, "command": command, "log": str(log.relative_to(ROOT)), "status": "running"}
            manifest["stages"].append(record)
            save()
            print(f"Starting {name}; log: {log.relative_to(ROOT)}", flush=True)
            started = time.monotonic()
            try:
                run_stage(command, environment, log)
                if name == "empirical":
                    manifest["verified_raw_inputs"] = verify_source_archives(require_all=True)
            except BaseException as error:
                record.update(status="failed", error=str(error))
                raise
            finally:
                record["elapsed_seconds"] = time.monotonic() - started
                save()
            record["status"] = "completed"
            save()
    except BaseException as error:
        manifest["status"] = "failed"
        manifest["error"] = str(error)
        save()
        raise
    manifest["status"] = "requested_stages_completed"
    save()
    print("Requested stages completed.", flush=True)
    if not manifest["paper_verification_requested"]:
        print("Manuscript assembly and verification were not run.", flush=True)
    if args.pilot:
        print("Pilot outputs do not reproduce the paper's 10,000-replication numerical results.", flush=True)


if __name__ == "__main__":
    main()
