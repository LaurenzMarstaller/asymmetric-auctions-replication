"""Exercise the notebook's paper design, controls and saved-result routing."""
import json
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = REPO_ROOT / "simulation/simulation.ipynb"


def cells():
    return {cell["id"]: "".join(cell["source"])
            for cell in json.loads(NOTEBOOK_PATH.read_text())["cells"]}


def configure(monkeypatch, **overrides):
    for name in list(os.environ):
        if name.startswith("AUCTIONS_"):
            monkeypatch.delenv(name)
    for name, value in overrides.items():
        monkeypatch.setenv("AUCTIONS_" + name, str(int(value)) if isinstance(value, bool) else str(value))
    source = cells()
    scope = {}
    exec(compile(source["setup-imports"], "notebook-setup", "exec"), scope)
    exec(compile(source["config-parameters"], "notebook-config", "exec"), scope)
    # Build the actual scientific configuration without creating a run on disk.
    exec(compile(source["scenario-setup"].split("GIT_METADATA =", 1)[0], "notebook-design", "exec"), scope)
    return scope


@pytest.mark.parametrize("working_directory", [".", "simulation"])
def test_notebook_resolves_repository(monkeypatch, working_directory):
    monkeypatch.chdir(REPO_ROOT / working_directory)
    scope = {}
    exec(compile(cells()["setup-imports"], "notebook-setup", "exec"), scope)
    assert scope["REPO_ROOT"] == REPO_ROOT
    assert scope["SRC_DIR"] == REPO_ROOT / "src"


def test_default_design_contains_all_and_only_paper_settings(monkeypatch):
    scope = configure(monkeypatch)
    actual = {(name, size, bw) for name, pairs in scope["ACTIVE_DENSITY_SETTINGS"].items()
              for size, bw in pairs}
    expected = {("hetero_winner", size, 1.0) for size in (500, 1250, 2500, 5000, 12500, 25000)}
    expected |= {("hetero_winner", 2500, bw) for bw in (.5, 2, 3, 5)}
    expected |= {("homo_all", size, 1.0) for size in (100, 1000)}
    expected |= {(name, 5000, 1.0) for name in ("homo_winner", "placebo_winner", "homo_f2_winner", "placebo_f2_winner")}
    assert actual == expected
    assert sum(map(len, scope["ACTIVE_DENSITY_SETTINGS"].values())) == 16
    assert scope["N_SIMS"] == 10000
    assert scope["RUN_DENSITY"] and scope["RUN_COUNTERFACTUALS"]
    assert scope["RUN_GRID_AUDIT"] is False
    config = scope["CDF_STUDY_CONFIG"]
    assert config.l_values == (500, 1250, 2500, 5000, 12500, 25000)
    assert config.n_sims == 10000 and config.seed_start == 1
    assert (len(actual) + len(config.l_values)) * scope["N_SIMS"] == 220000
    assert not any(spec["counterfactual"] for spec in scope["ACTIVE_SCENARIO_SPECS"].values())


def test_quick_run_changes_only_replications_and_requested_seed(monkeypatch):
    production = configure(monkeypatch)
    quick = configure(monkeypatch, N_SIMS=20, SEED_START=61001)
    assert quick["ACTIVE_DENSITY_SETTINGS"] == production["ACTIVE_DENSITY_SETTINGS"]
    assert quick["SCENARIOS"] == production["SCENARIOS"]
    assert replace(quick["CDF_STUDY_CONFIG"], n_sims=10000, seed_start=1) == production["CDF_STUDY_CONFIG"]
    assert quick["SEED_START"] == 61001
    assert quick["N_SIMS"] == 20


def test_symmetry_benchmarks_hold_target_and_equilibrium_fixed(monkeypatch):
    scope = configure(monkeypatch, N_SIMS=2)
    pooled = scope["ACTIVE_SCENARIO_SPECS"]["homo_f2_winner"]
    split = scope["ACTIVE_SCENARIO_SPECS"]["placebo_f2_winner"]
    assert pooled["dgp"].mu == split["dgp"].mu1 == split["dgp"].mu2 == 1.0
    assert split["dgp"].symmetric_equilibrium
    assert (split["dgp"].n1, split["dgp"].n2) == (3, 2)
    values = np.linspace(.1, 2.5, 100)
    np.testing.assert_allclose(pooled["true_density"](values), split["true_density"][2](values))
    np.testing.assert_allclose(split["dgp"].bidOne(values), split["dgp"].bidTwo(values))
    np.testing.assert_allclose(pooled["dgp"].bidding_function(values, 5), split["dgp"].bidTwo(values), atol=1e-4)


def test_table_one_selects_only_matched_designs_and_baseline(monkeypatch):
    scope = configure(monkeypatch, TABLE_ONE_ONLY=True)
    assert scope["RUN_DENSITY"] and not scope["RUN_COUNTERFACTUALS"]
    pairs = scope["RUN_CONFIGURATION"]["matched_winner_samples"]
    settings = scope["ACTIVE_DENSITY_SETTINGS"]
    assert set(settings) == {"hetero_winner", *pairs, *pairs.values()}
    assert all(p == [(5000, 1.)] for p in settings.values())
    specs = scope["ACTIVE_SCENARIO_SPECS"]
    for pooled, split in pairs.items():
        assert specs[pooled]["matched_source"] is specs[split]["matched_source"]
        assert (specs[pooled]["paired_view"], specs[split]["paired_view"]) == ("pooled", "split")
    assert "matched_source" not in specs["hetero_winner"]


@pytest.mark.parametrize("target", [1, 2])
def test_one_sample_feeds_both_estimators_and_resumes_without_redrawing(monkeypatch, tmp_path, target):
    from heterogeneous_auctions.simulation.dgp import Heterogeneous_GPV_DGP
    from heterogeneous_auctions.simulation.estimators import GPV_Estimator_Two_Types_Winner_Only
    from heterogeneous_auctions.simulation.scenario_pipeline import scenario_runner

    scope = configure(monkeypatch, TABLE_ONE_ONLY=True, N_SIMS=2)
    pooled, split = list(scope["MATCHED_WINNERS"].items())[target - 1]
    samples, fits = [], []
    sample = Heterogeneous_GPV_DGP.sample
    fit = GPV_Estimator_Two_Types_Winner_Only.fit

    def observe_draw(self, *args, **kwargs):
        frame = sample(self, *args, **kwargs)
        # Also test that ties receive their exact right ranks in both arms.
        frame.loc[1, "winning_bid"] = frame.loc[0, "winning_bid"]
        samples.append(frame.copy())
        return frame

    def observe_fit(self, data, *args, **kwargs):
        fit(self, data, *args, **kwargs)
        fits.append((self, self._parse_winner_data(data)))
        return self

    monkeypatch.setattr(Heterogeneous_GPV_DGP, "sample", observe_draw)
    monkeypatch.setattr(GPV_Estimator_Two_Types_Winner_Only, "fit", observe_fit)

    def run(name, stage):
        return scenario_runner(name, scope["ACTIVE_SCENARIO_SPECS"][name], L=500, bandwidth_scalar=1.,
                               n_sims=2, seed_start=9, raw_batch_dir=tmp_path, stage=stage)

    run(pooled, "compute")
    run(split, "compute")
    a = run(pooled, "analyze")
    b = run(split, "analyze")
    assert len(samples) == 2 and len(fits) == 4
    assert len(list(tmp_path.rglob("*.npz"))) == 1
    for index, frame in enumerate(samples):
        (labeled, (b1, labels)), (unlabeled, (b2, pooled_labels)) = fits[2*index:2*index+2]
        assert (labeled.n1, labeled.n2, unlabeled.n1, unlabeled.n2) == (3, 2, 5, 0)
        np.testing.assert_array_equal(b1, frame.winning_bid)
        np.testing.assert_array_equal(b1, b2)
        np.testing.assert_array_equal(labels, frame.winner_group)
        assert (pooled_labels == 1).all()
        ranks = np.searchsorted(np.sort(b1), np.unique(b1), side="right") / len(b1)
        np.testing.assert_array_equal(labeled.H_at_nodes, ranks)
        np.testing.assert_array_equal(unlabeled.H_at_nodes, ranks)
    np.testing.assert_allclose(a.density.density_mean, np.mean([e.f1_on_v_grid for e, _ in fits[1::2]], axis=0))
    for j in (1, 2):
        curve = b.density[b.density.type_label.eq(f"type_{j}")].density_mean
        np.testing.assert_allclose(curve, np.mean([getattr(e, f"f{j}_on_v_grid") for e, _ in fits[::2]], axis=0))


@pytest.mark.parametrize("density,counterfactuals", [(True, True), (True, False), (False, True)])
def test_section_switches_route_only_requested_fits(monkeypatch, density, counterfactuals):
    scope = configure(monkeypatch, N_SIMS=2, RUN_DENSITY=density, RUN_COUNTERFACTUALS=counterfactuals, STAGE="compute")
    calls = []
    scope.update(
        scenario_pipeline=SimpleNamespace(scenario_orchestrator=lambda **kw: calls.append(("density", kw))),
        run_cdf_counterfactual_study=lambda *args, **kw: calls.append(("cdf", args)),
        update_run_manifest_status=lambda *args: None,
    )
    exec(compile(cells()["estimator-monte-carlo"], "notebook-compute", "exec"), scope)
    assert [name for name, _ in calls] == (["density"] if density else []) + (["cdf"] if counterfactuals else [])
    if density:
        assert calls[0][1]["scenario_settings"] == scope["DENSITY_SETTINGS"]
    else:
        assert scope["ACTIVE_DENSITY_SETTINGS"] == {}
        assert [s.scenario_id for s in scope["SCENARIOS"]] == ["hetero"]
    if counterfactuals:
        dgp, config, _ = calls[-1][1]
        assert (dgp.n1, dgp.n2) == (3, 2)
        assert config.n_sims == 2


@pytest.mark.parametrize("density,counterfactuals", [(True, True), (True, False), (False, True)])
def test_reporting_requires_all_requested_paper_figures(monkeypatch, density, counterfactuals):
    scope = configure(monkeypatch, N_SIMS=2, RUN_DENSITY=density, RUN_COUNTERFACTUALS=counterfactuals)
    plots, reports = [], []
    scope.update(
        diagnostics=SimpleNamespace(build_analysis_plots=lambda *args, **kw: plots.append("density") or {}),
        plot_cdf_counterfactual_study=lambda *args, **kw: plots.append("cdf") or [],
        build_paper_report=lambda *args, **kw: reports.append(kw),
    )
    exec(compile(cells()["plot-estimator-monte-carlo-density"], "notebook-report", "exec"), scope)
    assert plots == (["density"] if density else []) + (["cdf"] if counterfactuals else [])
    assert len(reports) == 1
    assert reports[0]["include_density"] is density
    assert (reports[0]["cdf_study_dir"] is not None) is counterfactuals
    assert reports[0]["density_l"] == 5000 and reports[0]["require_paper_figures"]


@pytest.mark.parametrize("stage,audit", [("all", False), ("analyze", False), ("all", True), ("analyze", True)])
def test_grid_audit_is_explicit_and_separate_from_plotting(monkeypatch, stage, audit):
    from heterogeneous_auctions.simulation import numerical_audit
    scope = configure(monkeypatch, STAGE=stage, RUN_GRID_AUDIT=audit)
    calls = []
    monkeypatch.setattr(numerical_audit, "run_cdf_grid_audit", lambda *args, **kw: calls.append(kw))
    exec(compile(cells()["numerical-grid-audit"], "notebook-audit", "exec"), scope)
    assert bool(calls) is audit
    if audit:
        assert calls[0]["l_values"] == (500, 2500, 25000)
    assert "run_cdf_grid_audit" not in cells()["plot-estimator-monte-carlo-density"]


def test_audit_selection_does_not_change_producing_configuration(monkeypatch):
    original = configure(monkeypatch)
    analysis = configure(monkeypatch, STAGE="analyze", RUN_GRID_AUDIT=True)
    assert analysis["RUN_CONFIGURATION"] == original["RUN_CONFIGURATION"]


@pytest.mark.parametrize("overrides,match", [
    ({"N_SIMS": 1}, "at least two"),
    ({"SEED_START": 0}, "positive starting seed"),
    ({"N_JOBS": 0}, "positive worker"),
    ({"RUN_DENSITY": False, "RUN_COUNTERFACTUALS": False}, "Enable density"),
    ({"RUN_GRID_AUDIT": True, "RUN_COUNTERFACTUALS": False}, "requires counterfactual summaries"),
    ({"RUN_GRID_AUDIT": True, "STAGE": "compute"}, "requires counterfactual summaries"),
    ({"RUN_DENSITY": "typo"}, "must be 0 or 1"),
    ({"STAGE": "typo"}, "must be all, compute or analyze"),
    ({"RUN_PROFILE": "light"}, "Retired settings"),
    ({"CDF_N_SIMS": 20}, "Retired settings"),
])
def test_invalid_or_retired_controls_fail_before_execution(monkeypatch, overrides, match):
    with pytest.raises(ValueError, match=match):
        configure(monkeypatch, **overrides)


def test_git_is_optional_and_outputs_remain_local():
    source = cells()
    assert "GIT_METADATA = git_metadata(REPO_ROOT)" in source["scenario-setup"]
    assert 'GIT_METADATA["commit"] or "unversioned"' in source["scenario-setup"]
    assert 'OUTPUT_DIR / "simulation_runtime" / "raw"' in source["config-parameters"]
    assert 'if EXECUTION_STAGE == "analyze":' in source["scenario-setup"]
    assert "write_analysis_manifest" in source["scenario-setup"]


@pytest.mark.parametrize("stage,enabled,requires_tables", [
    ("all", False, False), ("analyze", False, False), ("compute", True, False),
    ("all", True, True), ("analyze", True, True),
])
def test_counterfactual_reporting_requires_only_requested_tables(tmp_path, stage, enabled, requires_tables):
    scope = dict(ANALYSIS_ROOT=tmp_path, REPO_ROOT=REPO_ROOT, EXECUTION_STAGE=stage,
                 RUN_COUNTERFACTUALS=enabled, CDF_STUDY_DIR=tmp_path / "cdf_study")
    source = compile(cells()["run-scenarios-and-save"], "notebook-cdf-report", "exec")
    if requires_tables:
        with pytest.raises(RuntimeError, match="did not produce its required tables"):
            exec(source, scope)
    else:
        exec(source, scope)
    assert not list(tmp_path.iterdir())
