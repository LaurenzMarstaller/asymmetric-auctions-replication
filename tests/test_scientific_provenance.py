"""Scientific cache identity must survive resumes without hiding input changes."""
from functools import partial
import json

import numpy as np
import pytest

from heterogeneous_auctions.simulation.dgp import GPV_DGP, Heterogeneous_GPV_DGP
from heterogeneous_auctions.simulation.estimators import GPV_Estimator
from heterogeneous_auctions.simulation.provenance import git_metadata, implementation_provenance, scientific_configuration
from heterogeneous_auctions.simulation.raw_batches import (
    RawBatchError, RunManifestError, build_run_manifest, configuration_hash,
    read_run_manifest, resolve_calculation_manifest, write_analysis_manifest, write_run_manifest,
)
from heterogeneous_auctions.simulation.simulation_runner import run_simulation
from heterogeneous_auctions.simulation.completion_study import CompletionStudyConfig, run_completion_study


class ConstantDGP:
    def __init__(self, value):
        self.value = value
        self.calls = 0

    def sample(self, L, I, seed, **kwargs):
        self.calls += 1
        return np.full((L, I), self.value)


class ConstantEstimator:
    def __init__(self, multiplier=1):
        self.multiplier = multiplier

    def fit(self, data, I, **kwargs):
        self.v_grid = np.linspace(0, 1, 5)
        self.f_on_v_grid = np.full(5, np.mean(data) * self.multiplier)


def test_raw_cache_rejects_changed_dgp_and_constructor_but_resumes_same_inputs(tmp_path):
    dgp = ConstantDGP(1)
    kwargs = dict(make_estimator=partial(ConstantEstimator, multiplier=1), L=2, I=2,
                  n_sims=2, raw_batch_dir=tmp_path, raw_batch_size=2, progress_every=0)
    first = run_simulation(dgp, **kwargs)
    again = run_simulation(dgp, **kwargs)
    assert dgp.calls == 2
    np.testing.assert_array_equal(first["y_values"], again["y_values"])
    with pytest.raises(RawBatchError, match="scientific configuration"):
        run_simulation(ConstantDGP(2), **kwargs)
    kwargs["make_estimator"] = partial(ConstantEstimator, multiplier=2)
    with pytest.raises(RawBatchError, match="scientific configuration"):
        run_simulation(dgp, **kwargs)


def test_distribution_and_kernel_are_part_of_scientific_configuration():
    default = scientific_configuration(GPV_DGP())
    uniform = scientific_configuration(GPV_DGP(distribution_family="uniform"))
    assert default != uniform
    assert scientific_configuration(partial(GPV_Estimator, kernel="triweight")) != (
        scientific_configuration(partial(GPV_Estimator, kernel="gaussian")))


def test_equilibrium_grid_and_solver_tolerance_change_dgp_identity():
    base = scientific_configuration(Heterogeneous_GPV_DGP(n_grid=100))
    finer = scientific_configuration(Heterogeneous_GPV_DGP(n_grid=200))
    tolerance = scientific_configuration(Heterogeneous_GPV_DGP(n_grid=100, tol=1e-10))
    assert base != finer
    assert base != tolerance


def test_source_bytes_include_untracked_modules_and_reject_compute_resume(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    module = source / "new_untracked_module.py"
    module.write_text("x = 1\n")
    first = implementation_provenance(source_root=source)
    assert "new_untracked_module.py" in first["source_sha256"]
    cache = tmp_path / "cache"
    fingerprint = resolve_calculation_manifest(cache, {"grid": 100}, first, compute_missing=True)
    before = (cache / "calculation_manifest.json").read_bytes()
    module.write_text("x = 2\n")
    second = implementation_provenance(source_root=source)
    with pytest.raises(RawBatchError, match="producing implementation"):
        resolve_calculation_manifest(cache, {"grid": 100}, second, compute_missing=True)
    assert resolve_calculation_manifest(cache, {"grid": 100}, second, compute_missing=False) == fingerprint
    assert (cache / "calculation_manifest.json").read_bytes() == before
    analysis = json.loads(next((cache / "analyses").glob("*.json")).read_text())
    assert analysis["producing_fingerprint"] == fingerprint
    assert analysis["analysis_provenance"] == second


def test_git_label_changes_do_not_block_identical_code_or_relabel_producer(tmp_path):
    old = build_run_manifest(run_id="same", code_commit="old-source", configuration={"x": 1})
    new = build_run_manifest(run_id="same", code_commit="new-source", configuration={"x": 1})
    write_run_manifest(tmp_path, old)
    write_run_manifest(tmp_path, new)
    analysis_path = write_analysis_manifest(tmp_path, code_commit="new-source")
    assert read_run_manifest(tmp_path) == old
    analysis = json.loads(analysis_path.read_text())
    assert analysis["producing_code_commit"] == "old-source"
    assert analysis["analysis_code_commit"] == "new-source"


def test_git_is_optional_and_missing_executable_is_not_an_execution_gate(tmp_path, monkeypatch):
    assert git_metadata(tmp_path) == {"commit": None, "dirty": None}

    def unavailable(*args, **kwargs):
        raise FileNotFoundError("git is not installed")
    monkeypatch.setattr("subprocess.check_output", unavailable)
    assert git_metadata(tmp_path) == {"commit": None, "dirty": None}


def test_conflict_and_cache_copies_do_not_change_scientific_identity(tmp_path):
    (tmp_path / "valid_module.py").write_text("value = 1\n")
    original = implementation_provenance(source_root=tmp_path)
    (tmp_path / "valid_module (# Edit conflict #).py").write_text("value = 2\n")
    cache = tmp_path / "__pycache__"
    cache.mkdir()
    (cache / "stale.py").write_text("value = 3\n")
    assert implementation_provenance(source_root=tmp_path) == original


def test_completion_rejects_changed_equilibrium_before_reusing_records(tmp_path):
    config = CompletionStudyConfig(l_values=(50,), n_sims=2, minimum_density_grid=100)
    run_completion_study(Heterogeneous_GPV_DGP(n_grid=100), config, tmp_path)
    path = tmp_path / "seeds_L50.csv"
    before = path.read_bytes()
    with pytest.raises(ValueError, match="different configuration"):
        run_completion_study(Heterogeneous_GPV_DGP(n_grid=200), config, tmp_path)
    assert path.read_bytes() == before


def test_source_change_during_fit_is_not_saved_under_old_fingerprint(tmp_path, monkeypatch):
    from heterogeneous_auctions.simulation import simulation_runner as runner
    dgp = ConstantDGP(1)
    monkeypatch.setattr(runner, "implementation_provenance",
                        lambda *args: {"source": "before" if dgp.calls == 0 else "after"})
    with pytest.raises(RawBatchError, match="refusing to save"):
        run_simulation(dgp, ConstantEstimator, L=2, I=2, n_sims=2,
                       raw_batch_dir=tmp_path, progress_every=0)
    assert not list(tmp_path.glob("*.npz"))
