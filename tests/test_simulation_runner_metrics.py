import numpy as np
import pandas as pd
import pytest

from heterogeneous_auctions.simulation import simulation_runner as simulation_runner_module
from heterogeneous_auctions.simulation.raw_batches import read_raw_batch
from heterogeneous_auctions.simulation.simulation_runner import run_sim, run_simulation


def test_true_density_resolution_accepts_only_project_input_formats() -> None:
    def density_1(x):
        return np.ones_like(x, dtype=float)

    def density_2(x):
        return np.full_like(x, 2.0, dtype=float)

    assert simulation_runner_module._resolve_true_density_for_type({1: density_1, 2: density_2}, 2) is density_2
    assert simulation_runner_module._resolve_true_density_for_type(density_1, 1) is density_1
    assert simulation_runner_module._resolve_true_density_for_type([density_1, density_2], 1) is None


class _SeedEchoDGP:
    def sample(self, L, I, seed, **kwargs):
        return np.array([float(seed)], dtype=float)


class _CountingDGP(_SeedEchoDGP):
    def __init__(self):
        self.calls = 0

    def sample(self, L, I, seed, **kwargs):
        self.calls += 1
        return super().sample(L, I, seed, **kwargs)


class _WinnerGroupDGP:
    def sample(self, L, I, seed, **kwargs):
        del L, I, kwargs
        winner_groups = [1, 1, 1, 2] if seed == 1 else [1, 2, 2, 2]
        return pd.DataFrame(
            {
                "winning_bid": np.full(4, float(seed)),
                "winner_group": winner_groups,
            }
        )


class _SingleTypeEstimator:
    def fit(self, data, I, bandwidth_scalar=1.0, **kwargs):
        seed_val = float(np.asarray(data, dtype=float).reshape(-1)[0])
        s = float(bandwidth_scalar)
        self.v_grid = np.array([0.0, 1.0], dtype=float)
        self.f_on_v_grid = np.array([s * seed_val, s * (seed_val + 2.0)], dtype=float)
        return self


class _TwoTypeEstimator:
    def fit(self, data, I, bandwidth_scalar=1.0, **kwargs):
        seed_val = float(np.asarray(data, dtype=float).reshape(-1)[0])
        s = float(bandwidth_scalar)
        self.v_grid = np.array([0.0, 1.0], dtype=float)
        self.f1_on_v_grid = np.array([s * seed_val, s * (seed_val + 1.0)], dtype=float)
        self.f2_on_v_grid = np.array([2.0 * s * seed_val, 2.0 * s * (seed_val + 1.0)], dtype=float)
        self.f_on_v_grid = self.f1_on_v_grid
        return self


class _TrimAnchorSingleTypeEstimator:
    def fit(self, data, I, bandwidth_scalar=1.0, **kwargs):
        del I, bandwidth_scalar, kwargs
        seed_val = float(np.asarray(data, dtype=float).reshape(-1)[0])
        self.v_grid = np.array([0.0, 1.0], dtype=float)
        self.f_on_v_grid = np.array([seed_val, seed_val + 1.0], dtype=float)
        self.trim_pseudo_low_raw = seed_val + 0.10
        self.trim_pseudo_high_raw = seed_val + 1.10
        self.trim_pseudo_low_padded = seed_val + 0.20
        self.trim_pseudo_high_padded = seed_val + 1.00
        return self


class _TrimAnchorTwoTypeEstimator:
    def fit(self, data, I, bandwidth_scalar=1.0, **kwargs):
        del I, bandwidth_scalar, kwargs
        seed_val = float(np.asarray(data, dtype=float).reshape(-1)[0])
        self.v_grid = np.array([0.0, 1.0], dtype=float)
        self.f1_on_v_grid = np.array([seed_val, seed_val + 1.0], dtype=float)
        self.f2_on_v_grid = np.array([seed_val + 2.0, seed_val + 3.0], dtype=float)
        self.f_on_v_grid = self.f1_on_v_grid
        self.trim_pseudo_bounds_by_type = {
            1: (seed_val + 0.10, seed_val + 1.10),
            2: (seed_val + 0.20, seed_val + 1.20),
        }
        self.trim_pseudo_bounds_padded_by_type = {
            1: (seed_val + 0.25, seed_val + 0.95),
            2: (seed_val + 0.35, seed_val + 1.05),
        }
        return self


def test_run_sim_runs_single_iteration() -> None:
    out = run_sim(
        dgp=_SeedEchoDGP(),
        make_estimator=lambda: _SingleTypeEstimator(),
        L=5,
        I=3,
        seed=7,
        bandwidth_scalar=2.0,
    )

    assert out["seed"] == 7
    assert out["is_multi_type"] is False
    assert np.allclose(out["x"], np.array([0.0, 1.0]))
    assert np.allclose(out["y"], np.array([14.0, 18.0]))
    assert np.isclose(out["bandwidth_scalar"], 2.0)
    assert "counterfactual_row" not in out


def test_run_simulation_pointwise_metrics_single_type() -> None:
    out = run_simulation(
        dgp=_SeedEchoDGP(),
        make_estimator=lambda: _SingleTypeEstimator(),
        L=5,
        I=3,
        n_sims=2,
        seeds=[1, 2],
        bandwidth_scalar=1.5,
        n_jobs=1,
        progress_every=0,
        true_density=lambda x: np.array([1.5, 4.5], dtype=float),
    )

    assert np.isclose(out["y_values"][0, 0], 1.5)
    assert np.allclose(out["curves"]["mean"], np.array([2.25, 5.25]))
    assert np.allclose(out["pointwise_variance"], np.array([0.5625, 0.5625]))
    assert np.allclose(out["pointwise_bias"], np.array([0.75, 0.75]))
    assert np.allclose(out["pointwise_mse"], np.array([1.125, 1.125]))
    assert out["pointwise_squared_error_by_sim"].shape == (2, 2)
    assert np.isclose(out["empirical_avg_winning_bid_mean"], 1.5)
    assert np.isclose(out["empirical_avg_winning_bid_variance"], 0.5)
    assert out["empirical_avg_winning_bid_n"] == 2


def test_run_simulation_resumes_from_raw_batches(tmp_path) -> None:
    dgp = _CountingDGP()
    kwargs = {
        "dgp": dgp,
        "make_estimator": lambda: _SingleTypeEstimator(),
        "L": 5,
        "I": 3,
        "n_sims": 3,
        "seeds": [1, 2, 3],
        "n_jobs": 1,
        "progress_every": 0,
        "raw_batch_dir": tmp_path,
        "raw_batch_prefix": "scenario=test/L=5/bandwidth=1",
        "raw_batch_size": 2,
    }
    first = run_simulation(**kwargs)
    assert dgp.calls == 3

    second = run_simulation(**kwargs)

    assert dgp.calls == 3
    assert np.array_equal(first["y_values"], second["y_values"])
    assert len(list(tmp_path.rglob("*.npz"))) == 2


def test_type_trim_bounds_survive_raw_batch_resume_and_analysis(tmp_path) -> None:
    dgp = _CountingDGP()
    kwargs = {
        "dgp": dgp,
        "make_estimator": _TrimAnchorTwoTypeEstimator,
        "L": 5, "I": 3, "n_jobs": 1, "progress_every": 0,
        "raw_batch_dir": tmp_path,
        "raw_batch_prefix": "scenario=trim/L=5/bandwidth=1",
        "raw_batch_size": 1,
    }
    first = run_simulation(**kwargs, n_sims=2, seeds=[1, 2])
    assert dgp.calls == 2
    np.testing.assert_allclose(first["median_trim_pseudo_bounds_raw_by_type"][1], [1.6, 2.6])
    saved = read_raw_batch(sorted(tmp_path.rglob("*.npz"))[0])[0]
    assert "1" in saved["meta"]["trim_pseudo_bounds_by_type"]

    # A resumed run mixes two serialized records with one fresh, integer-key
    # record. All three must contribute to the median rather than only the new fit.
    resumed = run_simulation(**kwargs, n_sims=3, seeds=[1, 2, 3])
    assert dgp.calls == 3
    analyzed = run_simulation(**kwargs, n_sims=3, seeds=[1, 2, 3], compute_missing=False)
    assert dgp.calls == 3
    for output in (resumed, analyzed):
        np.testing.assert_allclose(output["median_trim_pseudo_bounds_raw_by_type"][1], [2.1, 3.1])
        np.testing.assert_allclose(output["median_trim_pseudo_bounds_raw_by_type"][2], [2.2, 3.2])
        np.testing.assert_allclose(output["median_trim_pseudo_bounds_padded_by_type"][1], [2.25, 2.95])
        np.testing.assert_allclose(output["median_trim_pseudo_bounds_padded_by_type"][2], [2.35, 3.05])
    np.testing.assert_array_equal(resumed["y_values"], analyzed["y_values"])


def test_compute_then_analyze_uses_saved_fits_without_refitting(tmp_path, monkeypatch) -> None:
    dgp = _CountingDGP()
    fit_count = 0

    def make_estimator():
        nonlocal fit_count
        fit_count += 1
        return _TwoTypeEstimator()

    monkeypatch.setattr(
        simulation_runner_module,
        "_compute_counterfactual_row",
        lambda estimator, data, seed, counterfactual_config=None: {"seed": seed, "counterfactual_error": ""},
    )
    monkeypatch.setattr(
        simulation_runner_module,
        "_compute_theoretical_revenues",
        lambda dgp, grid_size, counterfactual_targets=None: {},
    )
    kwargs = {
        "dgp": dgp,
        "make_estimator": make_estimator,
        "L": 5,
        "I": 3,
        "n_sims": 3,
        "seeds": [1, 2, 3],
        "n_jobs": 1,
        "progress_every": 0,
        "raw_batch_dir": tmp_path,
        "raw_batch_prefix": "scenario=test/L=5/bandwidth=1",
        "raw_batch_size": 2,
        "counterfactual": True,
    }
    computed = run_simulation(**kwargs, aggregate=False)
    assert computed["n_sims"] == 3
    assert dgp.calls == 3
    assert fit_count == 3

    analyzed = run_simulation(**kwargs, compute_missing=False)
    assert dgp.calls == 3
    assert fit_count == 3
    assert analyzed["n_sims"] == 3
    assert len(analyzed["counterfactual_runs_df"]) == 3


def test_run_simulation_records_type1_win_share() -> None:
    out = run_simulation(
        dgp=_WinnerGroupDGP(),
        make_estimator=lambda: _SingleTypeEstimator(),
        L=4,
        I=3,
        n_sims=2,
        seeds=[1, 2],
        n_jobs=1,
        progress_every=0,
    )

    assert np.isclose(out["empirical_type1_win_share_mean"], 0.5)
    assert np.isclose(out["empirical_type1_win_share_variance"], 0.125)


def test_run_simulation_pointwise_metrics_two_type() -> None:
    out = run_simulation(
        dgp=_SeedEchoDGP(),
        make_estimator=lambda: _TwoTypeEstimator(),
        L=5,
        I=3,
        n_sims=2,
        seeds=[1, 2],
        bandwidth_scalar=1.0,
        n_jobs=1,
        progress_every=0,
        true_density={
            1: lambda x: np.array([1.0, 2.0], dtype=float),
            2: lambda x: np.array([2.0, 4.0], dtype=float),
        },
    )

    assert np.allclose(out["curves_by_type"][1]["mean"], np.array([1.5, 2.5]))
    assert np.allclose(out["curves_by_type"][2]["mean"], np.array([3.0, 5.0]))
    assert np.allclose(out["pointwise_variance_by_type"][1], np.array([0.25, 0.25]))
    assert np.allclose(out["pointwise_variance_by_type"][2], np.array([1.0, 1.0]))
    assert np.allclose(out["pointwise_bias_by_type"][1], np.array([0.5, 0.5]))
    assert np.allclose(out["pointwise_bias_by_type"][2], np.array([1.0, 1.0]))
    assert np.allclose(out["pointwise_mse_by_type"][1], np.array([0.5, 0.5]))
    assert np.allclose(out["pointwise_mse_by_type"][2], np.array([2.0, 2.0]))
    assert out["pointwise_squared_error_by_sim_by_type"][1].shape == (2, 2)
    assert out["pointwise_squared_error_by_sim_by_type"][2].shape == (2, 2)


def test_run_simulation_uses_bandwidth_scalar() -> None:
    out = run_simulation(
        dgp=_SeedEchoDGP(),
        make_estimator=lambda: _SingleTypeEstimator(),
        L=5,
        I=3,
        n_sims=2,
        seeds=[1, 2],
        bandwidth_scalar=2.0,
        n_jobs=1,
        progress_every=0,
    )

    assert np.isclose(out["bandwidth_scalar"], 2.0)
    assert np.allclose(out["curves"]["mean"], np.array([3.0, 7.0]))


def test_run_simulation_uses_default_bandwidth_scalar() -> None:
    out = run_simulation(
        dgp=_SeedEchoDGP(),
        make_estimator=lambda: _SingleTypeEstimator(),
        L=5,
        I=3,
        n_sims=2,
        seeds=[1, 2],
        n_jobs=1,
        progress_every=0,
    )

    assert np.isclose(out["bandwidth_scalar"], 1.0)
    assert np.allclose(out["curves"]["mean"], np.array([1.5, 3.5]))


def test_run_simulation_aggregates_trim_anchors_single_type() -> None:
    out = run_simulation(
        dgp=_SeedEchoDGP(),
        make_estimator=lambda: _TrimAnchorSingleTypeEstimator(),
        L=5,
        I=3,
        n_sims=3,
        seeds=[1, 3, 100],
        n_jobs=1,
        progress_every=0,
    )

    assert np.isclose(out["median_trim_pseudo_low_raw"], 3.10)
    assert np.isclose(out["median_trim_pseudo_high_raw"], 4.10)
    assert np.isclose(out["median_trim_pseudo_low_padded"], 3.20)
    assert np.isclose(out["median_trim_pseudo_high_padded"], 4.00)


def test_run_simulation_aggregates_trim_anchors_by_type() -> None:
    out = run_simulation(
        dgp=_SeedEchoDGP(),
        make_estimator=lambda: _TrimAnchorTwoTypeEstimator(),
        L=5,
        I=3,
        n_sims=3,
        seeds=[1, 2, 100],
        n_jobs=1,
        progress_every=0,
    )

    raw_by_type = out["median_trim_pseudo_bounds_raw_by_type"]
    padded_by_type = out["median_trim_pseudo_bounds_padded_by_type"]
    assert np.isclose(raw_by_type[1][0], 2.10)
    assert np.isclose(raw_by_type[1][1], 3.10)
    assert np.isclose(raw_by_type[2][0], 2.20)
    assert np.isclose(raw_by_type[2][1], 3.20)
    assert np.isclose(padded_by_type[1][0], 2.25)
    assert np.isclose(padded_by_type[1][1], 2.95)
    assert np.isclose(padded_by_type[2][0], 2.35)
    assert np.isclose(padded_by_type[2][1], 3.05)

class _CounterfactualDGP:
    def __init__(self):
        self.a = 0.0
        self.b = 1.0
        self.n1 = 2
        self.n2 = 1
        self.dgp1 = self
        self.dgp2 = self

    def sample(self, L, I, seed, **kwargs):
        return np.array([float(seed)], dtype=float)

    def F(self, x):
        arr = np.asarray(x, dtype=float)
        return np.clip(arr, 0.0, 1.0)

    def pdf(self, x):
        arr = np.asarray(x, dtype=float)
        return np.where((arr >= 0.0) & (arr <= 1.0), 1.0, 0.0)

    def bidOne(self, v):
        return np.asarray(v, dtype=float) * 0.8

    def bidTwo(self, v):
        return np.asarray(v, dtype=float) * 0.7


class _CounterfactualEstimator:
    def fit(self, data, I, bandwidth_scalar=1.0, **kwargs):
        seed_val = float(np.asarray(data, dtype=float).reshape(-1)[0])
        self.v_grid = np.array([0.0, 1.0], dtype=float)
        self.f1_on_v_grid = np.array([seed_val, seed_val + 1.0], dtype=float)
        self.f2_on_v_grid = np.array([seed_val + 2.0, seed_val + 3.0], dtype=float)
        self.f_on_v_grid = self.f1_on_v_grid
        self.n1 = 2
        self.n2 = 1
        self.winner_only = True
        return self


def test_counterfactual_targets_are_validated_and_default_to_legacy_set() -> None:
    assert simulation_runner_module._counterfactual_targets_from_config(None) == (
        "baseline",
        "spa",
        "add_type1",
        "add_type2",
    )
    assert simulation_runner_module._counterfactual_targets_from_config(
        {"counterfactual_targets": ["spa", "spa"]}
    ) == ("spa",)
    with pytest.raises(ValueError, match="Unknown counterfactual target"):
        simulation_runner_module._counterfactual_targets_from_config(
            {"counterfactual_targets": ["not_a_target"]}
        )
    with pytest.raises(ValueError, match="at least one"):
        simulation_runner_module._counterfactual_targets_from_config(
            {"counterfactual_targets": []}
        )


def test_compute_counterfactual_row_spa_only_skips_other_targets(monkeypatch) -> None:
    def _forbidden(*args, **kwargs):
        raise AssertionError("unrequested counterfactual was evaluated")

    monkeypatch.setattr(simulation_runner_module, "baseline_revenues", _forbidden)
    monkeypatch.setattr(simulation_runner_module, "counterfactual_add_type1", _forbidden)
    monkeypatch.setattr(simulation_runner_module, "counterfactual_add_type2", _forbidden)
    monkeypatch.setattr(
        simulation_runner_module,
        "counterfactual_spa",
        lambda *args, **kwargs: {
            "rev_spa_hat": 1.1,
            "rev_spa_hat_pessimistic": 1.0,
            "rev_spa_hat_optimistic": 1.2,
        },
    )

    row = simulation_runner_module._compute_counterfactual_row(
        estimator=object(),
        data=None,
        seed=7,
        counterfactual_config={
            "counterfactual_targets": ["spa"],
            "mass_completion_modes": ["pessimistic", "optimistic"],
        },
    )

    assert row["seed"] == 7
    assert np.isclose(row["rev_spa_hat_pessimistic"], 1.0)
    assert np.isclose(row["rev_spa_hat_optimistic"], 1.2)
    assert "rev_fpa_structural" not in row
    assert "rev_fpa_cf_add_t1_hat" not in row
    assert "rev_fpa_cf_add_t2_hat" not in row
    assert row["counterfactual_error"] == ""


def test_requested_spa_failures_keep_mode_columns_as_nan(monkeypatch) -> None:
    def _fail(*args, **kwargs):
        raise RuntimeError("bad SPA fit")

    monkeypatch.setattr(simulation_runner_module, "counterfactual_spa", _fail)
    row = simulation_runner_module._compute_counterfactual_row(
        estimator=object(),
        data=None,
        seed=3,
        counterfactual_config={
            "counterfactual_targets": ["spa"],
            "mass_completion_modes": ["pessimistic", "optimistic"],
        },
    )

    assert np.isnan(row["rev_spa_hat"])
    assert np.isnan(row["rev_spa_hat_pessimistic"])
    assert np.isnan(row["rev_spa_hat_optimistic"])
    assert "bad SPA fit" in row["counterfactual_error"]


def test_spa_only_theory_skips_all_fpa_calculations(monkeypatch) -> None:
    def _forbidden(*args, **kwargs):
        raise AssertionError("FPA theory was evaluated")

    monkeypatch.setattr(
        simulation_runner_module,
        "expected_fpa_revenue_two_types_from_value_pdfs_and_strategies",
        _forbidden,
    )
    monkeypatch.setattr(simulation_runner_module, "solve_asym_fpa_from_value_pdf", _forbidden)

    theory = simulation_runner_module._compute_theoretical_revenues(
        _CounterfactualDGP(),
        grid_size=200,
        counterfactual_targets=["spa"],
    )

    assert np.isfinite(theory["rev_spa_true"])
    assert np.isnan(theory["rev_fpa_true"])
    assert np.isnan(theory["rev_fpa_cf_add_t1_true"])
    assert np.isnan(theory["rev_fpa_cf_add_t2_true"])
    assert theory["theoretical_revenue_error"] == ""


def test_spa_only_summaries_keep_requested_invalid_modes_and_no_solver_rows() -> None:
    runs = pd.DataFrame(
        {
            "seed": [1, 2],
            "rev_spa_hat_pessimistic": [1.0, np.nan],
            "rev_spa_hat_optimistic": [1.2, np.nan],
            "counterfactual_error": ["", "bad fit"],
        }
    )
    summary = simulation_runner_module.build_counterfactual_revenue_summary(
        runs,
        {"rev_spa_true": 1.1},
    )

    assert summary["mechanism"].tolist() == ["switch_to_spa", "switch_to_spa"]
    assert summary["mass_completion"].tolist() == ["pessimistic", "optimistic"]
    assert summary["estimated_n"].tolist() == [1, 1]
    assert simulation_runner_module.build_counterfactual_solver_summary(runs).empty


def test_run_simulation_counterfactual_stats(monkeypatch) -> None:
    def _fake_counterfactual_row(estimator, data, seed, counterfactual_config=None):
        s = float(seed)
        return {
            "seed": int(seed),
            "rev_spa_hat": s + 1.0,
            "rev_fpa_cf_add_t1_hat": s + 2.0,
            "rev_fpa_cf_add_t2_hat": s + 3.0,
            "rev_spa_hat_normalize": s + 10.0,
            "rev_spa_hat_pessimistic": s + 20.0,
            "rev_spa_hat_optimistic": s + 30.0,
            "rev_fpa_cf_add_t1_hat_normalize": s + 11.0,
            "rev_fpa_cf_add_t1_hat_pessimistic": s + 21.0,
            "rev_fpa_cf_add_t1_hat_optimistic": s + 31.0,
            "rev_fpa_cf_add_t2_hat_normalize": s + 12.0,
            "rev_fpa_cf_add_t2_hat_pessimistic": s + 22.0,
            "rev_fpa_cf_add_t2_hat_optimistic": s + 32.0,
            "counterfactual_add_type1_normalize_first_attempt_succeeded": seed == 1,
            "counterfactual_add_type2_normalize_first_attempt_succeeded": True,
            "rev_fpa_structural": s + 4.0,
            "rev_fpa_observed": s + 5.0,
            "counterfactual_error": "",
        }

    def _fake_theory(dgp, grid_size=1500, counterfactual_targets=None):
        return {
            "theoretical_spa_revenue": 1.23,
            "theoretical_fpa_revenue": 0.98,
            "true_spa_revenue": 1.23,
            "true_fpa_revenue": 0.98,
            "rev_spa_true": 1.23,
            "rev_fpa_true": 0.98,
            "rev_fpa_cf_add_t1_true": 1.30,
            "rev_fpa_cf_add_t2_true": 1.40,
            "theoretical_revenue_error": "",
        }

    monkeypatch.setattr(simulation_runner_module, "_compute_counterfactual_row", _fake_counterfactual_row)
    monkeypatch.setattr(simulation_runner_module, "_compute_theoretical_revenues", _fake_theory)

    out = run_simulation(
        dgp=_CounterfactualDGP(),
        make_estimator=lambda: _CounterfactualEstimator(),
        L=5,
        I=3,
        n_sims=2,
        seeds=[1, 3],
        n_jobs=1,
        progress_every=0,
        counterfactual=True,
    )

    assert np.isclose(out["theoretical_spa_revenue"], 1.23)
    assert np.isclose(out["theoretical_fpa_revenue"], 0.98)
    assert np.isclose(out["true_fpa_revenue"], 0.98)
    assert "counterfactual_runs_df" in out
    assert out["counterfactual_runs_df"].shape[0] == 2
    revenue = out["counterfactual_revenue_summary"]
    assert revenue.shape[0] == 11
    row = revenue[
        (revenue["mass_completion"] == "pessimistic")
        & (revenue["mechanism"] == "add_one_type1")
    ].iloc[0]
    assert np.isclose(float(row["estimated_mean"]), 23.0)
    assert int(row["estimated_n"]) == 2
    assert np.isclose(float(row["estimated_p5"]), 22.1)
    assert np.isclose(float(row["estimated_p95"]), 23.9)
    baseline = revenue[revenue["mechanism"] == "baseline_fpa_observed"].iloc[0]
    assert np.isclose(float(baseline["estimated_mean"]), 7.0)

    solver = out["counterfactual_solver_diagnostics"]
    assert solver.shape[0] == 2
    row = solver[
        (solver["mass_completion"] == "normalize")
        & (solver["bidder_type"] == "type1")
    ].iloc[0]
    assert int(row["attempt_count"]) == 2
    assert np.isclose(float(row["success_percentage"]), 50.0)
