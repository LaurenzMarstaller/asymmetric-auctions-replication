"""The complete workflow delegates computation and fails on stale inputs/errors."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def launcher(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("replication_launcher", ROOT / "replicate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module.shutil, "which", lambda name: "/test/bin/latexmk" if name == "latexmk" else None)
    empirical = tmp_path / "empirical"
    empirical.mkdir()
    (empirical / "data-sources.json").write_text(json.dumps({"archives": []}))
    return module


def test_full_default_runs_canonical_stages_in_order_with_isolated_settings(launcher, monkeypatch):
    calls = []
    monkeypatch.setenv("AUCTIONS_RUN_DENSITY", "0")
    monkeypatch.setenv("AUCTIONS_SEED_START", "9000")
    monkeypatch.setenv("AUCTIONS_RAW_ROOT", "/another/project")
    monkeypatch.setenv("PYTHONPATH", "/another/package")
    monkeypatch.setattr(launcher, "run_stage", lambda command, environment, log: calls.append((command, environment)))
    launcher.main([])
    assert len(calls) == 3
    assert calls[0][0][-1] == "--_notebook"
    simulation, environment = calls[1]
    assert simulation[0] == sys.executable
    assert simulation[simulation.index("--n-sims") + 1] == "10000"
    assert "--density" in simulation and "--counterfactuals" in simulation and "--grid-audit" in simulation
    assert "AUCTIONS_RUN_DENSITY" not in environment
    assert environment["AUCTIONS_SEED_START"] == "1"
    assert environment["AUCTIONS_RAW_ROOT"] == str(launcher.ROOT / "outputs/simulation_runtime/raw")
    assert environment["PYTHONPATH"] == str(launcher.ROOT / "src")
    assert "heterogeneous_auctions.replication_reporting" in calls[2][0]
    assert "--build-pdf" in calls[2][0]
    assert "--pilot" not in calls[2][0]
    manifest = json.loads(next((launcher.ROOT / "outputs/replication").glob("**/workflow.json")).read_text())
    assert manifest["status"] == "requested_stages_completed"
    assert manifest["paper_verification_requested"] is True


def test_pilot_cannot_be_mistaken_for_full_replication(launcher, monkeypatch, capsys):
    commands = []
    monkeypatch.setattr(launcher, "run_stage", lambda command, environment, log: commands.append(command))
    launcher.main(["--pilot"])
    assert commands[1][commands[1].index("--n-sims") + 1] == "20"
    assert "--no-grid-audit" in commands[1]
    assert commands[1][-1] == "replication-pilot"
    assert "--pilot" in commands[2]
    assert "do not reproduce" in capsys.readouterr().out


def test_stage_failure_stops_later_computation_and_is_recorded(launcher, monkeypatch):
    commands = []

    def fail(command, environment, log):
        commands.append(command)
        raise subprocess.CalledProcessError(7, command)

    monkeypatch.setattr(launcher, "run_stage", fail)
    with pytest.raises(subprocess.CalledProcessError):
        launcher.main([])
    assert len(commands) == 1
    manifest = json.loads(next((launcher.ROOT / "outputs/replication").glob("**/workflow.json")).read_text())
    assert manifest["status"] == "failed"
    assert manifest["stages"][0]["status"] == "failed"


@pytest.mark.parametrize("arguments", [["--run-id", "../escape"], ["--workers", "0"],
                                        ["--simulation-stage", "compute"],
                                        ["--section", "assemble", "--skip-assembly"]])
def test_invalid_requests_fail_before_computation(launcher, monkeypatch, arguments):
    monkeypatch.setattr(launcher, "run_stage", lambda *args: pytest.fail("Unexpected computation"))
    with pytest.raises(SystemExit) as error:
        launcher.main(arguments)
    assert error.value.code == 2
    assert not (launcher.ROOT / "outputs").exists()


def test_analysis_resume_uses_saved_fit_stage_and_retains_full_audit(launcher):
    args = launcher.parser().parse_args(["--section", "simulations", "--simulation-stage", "analyze"])
    stages = launcher.stage_commands(args, "existing-run")
    assert len(stages) == 1
    command = stages[0][1]
    assert command[command.index("--stage") + 1] == "analyze"
    assert "--grid-audit" in command


def test_missing_tex_fails_before_costly_run_but_allows_numerical_only_work(launcher, monkeypatch, capsys):
    commands = []
    monkeypatch.setattr(launcher.shutil, "which", lambda name: None)
    monkeypatch.setattr(launcher, "run_stage", lambda command, environment, log: commands.append(command))
    with pytest.raises(SystemExit) as error:
        launcher.main([])
    assert error.value.code == 2
    assert "Install a TeX distribution providing latexmk" in capsys.readouterr().err
    assert commands == []
    assert not (launcher.ROOT / "outputs").exists()
    launcher.main(["--skip-assembly"])
    assert len(commands) == 2
    assert "heterogeneous_auctions.replication_reporting" not in commands[-1]


def test_official_input_hash_check_handles_missing_and_changed_archives(launcher):
    payload = b"documented public source"
    directory = launcher.ROOT / "empirical/data"
    directory.mkdir()
    source = directory.parent / "data-sources.json"
    source.write_text(json.dumps({"archives": [{"filename": "award.zip", "bytes": len(payload),
                                                "sha256": hashlib.sha256(payload).hexdigest()}]}))
    assert launcher.verify_source_archives(require_all=False) == []
    with pytest.raises(FileNotFoundError):
        launcher.verify_source_archives(require_all=True)
    archive = directory / "award.zip"
    archive.write_bytes(payload)
    assert len(launcher.verify_source_archives(require_all=True)) == 1
    archive.write_bytes(b"changed public source")
    with pytest.raises(ValueError, match="differs from data-sources.json"):
        launcher.verify_source_archives(require_all=False)


def test_notebook_executes_in_order_without_suppressing_cell_errors(launcher, monkeypatch):
    import heterogeneous_auctions

    monkeypatch.setattr(heterogeneous_auctions, "__file__", str(launcher.ROOT / "src/heterogeneous_auctions/__init__.py"))
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.chdir(launcher.ROOT)
    path = launcher.ROOT / "empirical/empirical.ipynb"
    source = json.dumps({"cells": [
        {"cell_type": "code", "id": "first", "source": ["value = 17\n"]},
        {"cell_type": "markdown", "id": "text", "source": ["not Python"]},
        {"cell_type": "code", "id": "failure", "source": ["raise ValueError(str(value))\n"]},
        {"cell_type": "code", "id": "unreachable", "source": ["raise AssertionError('continued')\n"]},
    ]})
    path.write_text(source)
    with pytest.raises(ValueError, match="17"):
        launcher.execute_empirical_notebook()
    assert path.read_text() == source


def test_headless_notebook_executes_actual_inline_magic_and_saves_figure(launcher, monkeypatch):
    import heterogeneous_auctions

    monkeypatch.setattr(heterogeneous_auctions, "__file__", str(launcher.ROOT / "src/heterogeneous_auctions/__init__.py"))
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.chdir(launcher.ROOT)
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.setenv("MPLCONFIGDIR", str(launcher.ROOT / "matplotlib"))
    path = launcher.ROOT / "empirical/empirical.ipynb"
    source = json.dumps({"cells": [
        {"cell_type": "code", "id": "setup", "source": [
            "get_ipython().run_line_magic('matplotlib', 'inline')\n",
            "import matplotlib.pyplot as plt\n",
            "values = [1, 4, 9]\n",
        ]},
        {"cell_type": "code", "id": "plot", "source": [
            "fig, ax = plt.subplots()\n",
            "ax.plot(values)\n",
            "fig.savefig('actual-inline-figure.png')\n",
            "plt.close(fig)\n",
        ]},
    ]})
    path.write_text(source)
    launcher.execute_empirical_notebook()
    assert (launcher.ROOT / "actual-inline-figure.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert path.read_text() == source


def test_execution_records_actual_python_and_packages(launcher):
    result = launcher.environment_record({key: '1' for key in
                                         ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')})
    assert result['python'] == '.'.join(map(str, sys.version_info[:3]))
    assert 'numpy' in {key.lower() for key in result['packages']}
    assert result['machine']
    assert 'thread_limits' in result
    assert result['numpy_configuration']


def test_combined_empirical_stage_verifies_downloaded_inputs(launcher, monkeypatch):
    calls = []
    monkeypatch.setattr(launcher, 'verify_source_archives',
                        lambda *, require_all: calls.append(require_all) or [])
    monkeypatch.setattr(launcher, 'run_stage', lambda *args: None)
    launcher.main(['--section', 'empirical'])
    assert calls == [False, True]
