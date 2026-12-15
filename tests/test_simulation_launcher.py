"""The launcher forwards notebook controls without defining a second design."""
import json
import os
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_launcher_forwards_explicit_controls_to_canonical_cells(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "environ", os.environ.copy())
    folder = tmp_path / "simulation"
    folder.mkdir()
    (folder / "simulation.ipynb").write_text(json.dumps({"cells": [
        {"cell_type": "code", "id": "probe", "source": [
            "import os, json\n",
            "from pathlib import Path\n",
            "Path('observed.json').write_text(json.dumps({k:v for k,v in os.environ.items() if k.startswith('AUCTIONS_')}))\n",
        ]},
    ]}))
    scope = {"__file__": str(tmp_path / "scripts/run_simulation_notebook.py"), "__name__": "launcher_test"}
    exec(compile((ROOT / "scripts/run_simulation_notebook.py").read_text(), "launcher", "exec"), scope)
    monkeypatch.setattr(sys, "argv", ["runner", "--n-sims", "20", "--no-density", "--counterfactuals",
                                      "--grid-audit", "--stage", "analyze", "--run-id", "saved-run"])
    monkeypatch.chdir(tmp_path)
    scope["main"]()
    actual = json.loads((tmp_path / "observed.json").read_text())
    assert actual["AUCTIONS_N_SIMS"] == "20"
    assert actual["AUCTIONS_RUN_DENSITY"] == "0"
    assert actual["AUCTIONS_RUN_COUNTERFACTUALS"] == "1"
    assert actual["AUCTIONS_RUN_GRID_AUDIT"] == "1"
    assert actual["AUCTIONS_STAGE"] == "analyze"
    assert actual["AUCTIONS_RUN_ID"] == "saved-run"


def test_retired_profile_argument_cannot_silently_launch_production(monkeypatch):
    scope = {"__file__": str(ROOT / "scripts/run_simulation_notebook.py"), "__name__": "launcher_test"}
    exec(compile((ROOT / "scripts/run_simulation_notebook.py").read_text(), "launcher", "exec"), scope)
    monkeypatch.setattr(sys, "argv", ["runner", "--profile", "light"])
    with pytest.raises(SystemExit) as exc:
        scope["main"]()
    assert exc.value.code == 2
