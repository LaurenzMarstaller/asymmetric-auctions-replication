#!/usr/bin/env python3
"""Run both notebooks and generate every figure, table and reported number."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def execute_notebook(relative_path):
    from IPython.terminal.interactiveshell import TerminalInteractiveShell
    from IPython.display import display

    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "src"))
    shell = TerminalInteractiveShell.instance(simple_prompt=True)
    scope = {"__name__": "__main__", "get_ipython": lambda: shell, "display": display}
    notebook = ROOT / relative_path
    for cell in json.loads(notebook.read_text())["cells"]:
        if cell["cell_type"] == "code":
            print(f"Executing {relative_path}: {cell['id']}", flush=True)
            exec(compile("".join(cell["source"]), f"{relative_path}:{cell['id']}", "exec"), scope)


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    environment = {k: v for k, v in os.environ.items() if not k.startswith("AUCTIONS_")}
    environment.update(PYTHONPATH=str(ROOT / "src"), MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1",
                       OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for folder in ("empirical", "simulation"):
        cache = ROOT / folder / ".cache"
        cache.mkdir(parents=True, exist_ok=True)
        environment.update(MPLCONFIGDIR=str(cache / "matplotlib"), IPYTHONDIR=str(cache / "ipython"))
        code = f"from replicate import execute_notebook; execute_notebook('{folder}/{folder}.ipynb')"
        with (cache / "execution.log").open("w") as log:
            with subprocess.Popen([sys.executable, "-u", "-c", code], cwd=ROOT, env=environment,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as process:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                status = process.wait()
            if status:
                raise subprocess.CalledProcessError(status, process.args)
    print("Completed. Open empirical/output/results.html and simulation/output/results.html.")


if __name__ == "__main__":
    main()
