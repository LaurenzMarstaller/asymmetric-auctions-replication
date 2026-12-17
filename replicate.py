#!/usr/bin/env python3
"""Run both replication notebooks from the package folder."""
import json
from pathlib import Path

from IPython.display import display
from IPython.terminal.interactiveshell import TerminalInteractiveShell


def execute_notebook(path):
    shell = TerminalInteractiveShell.instance(simple_prompt=True)
    scope = {"__name__": "__main__", "get_ipython": lambda: shell, "display": display}
    for cell in json.loads(path.read_text())["cells"]:
        if cell["cell_type"] == "code":
            print(f"{path}: {cell['id']}", flush=True)
            source = shell.input_transformer_manager.transform_cell("".join(cell["source"]))
            exec(compile(source, f"{path}:{cell['id']}", "exec"), scope)


if __name__ == "__main__":
    for folder in ("empirical", "simulation"):
        execute_notebook(Path(folder) / f"{folder}.ipynb")
