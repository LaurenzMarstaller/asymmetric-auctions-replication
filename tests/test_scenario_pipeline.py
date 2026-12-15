from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from heterogeneous_auctions.simulation import scenario_pipeline as scenario_pipeline_module
from heterogeneous_auctions.simulation.scenario_metrics import (
    counterfactual_estimate_table,
    scenario_metric_records,
)
from heterogeneous_auctions.simulation.scenario_pipeline import (
    scenario_orchestrator,
    scenario_runner,
)
from heterogeneous_auctions.simulation.diagnostics import (
    _distribution_zoom,
    _percentile_error_lengths,
    plot_densities,
    plot_pointwise_metrics_by_bandwidth,
    plot_pointwise_metrics_by_sample_size,
    plot_weighted_metrics_by_bandwidth,
    plot_counterfactual_diagnostics,
)


def test_counterfactual_error_bars_use_empirical_percentiles() -> None:
    rows = pd.DataFrame(
        {"estimated_mean": [10.0, 20.0], "estimated_p5": [7.0, 18.0], "estimated_p95": [12.0, 25.0]}
    )
    assert np.array_equal(
        _percentile_error_lengths(rows),
        np.array([[3.0, 2.0], [2.0, 5.0]]),
    )


def test_counterfactual_distribution_zoom_excludes_boundary_atom() -> None:
    values = np.concatenate([np.zeros(100), np.linspace(1.4, 1.6, 900)])
    low, high = _distribution_zoom(values)
    assert 1.35 < low < 1.45
    assert 1.55 < high < 1.65


def test_counterfactual_estimate_table_includes_only_present_targets_and_modes() -> None:
    runs = pd.DataFrame(
        {
            "seed": [1, 2],
            "rev_spa_hat_pessimistic": [1.0, np.nan],
            "rev_spa_hat_optimistic": [1.2, np.nan],
            "counterfactual_error": ["", "bad fit"],
        }
    )
    context = {
        "scenario_id": "hetero_winner",
        "setting": "hetero_winner",
        "is_heterogeneous": True,
        "winner_only": True,
        "n1": 3,
        "n2": 2,
        "total_bidders": 5,
        "L": 2500,
        "bandwidth_scalar": 1.0,
    }

    estimates = counterfactual_estimate_table(runs, context)

    assert estimates.shape[0] == 4
    assert set(estimates["mechanism"]) == {"switch_to_spa"}
    assert set(estimates["mass_completion"]) == {"pessimistic", "optimistic"}
    assert set(estimates["estimated_metric"]) == {
        "rev_spa_hat_pessimistic",
        "rev_spa_hat_optimistic",
    }


def _meta_homo(*, winner_only: bool, total_bidders: int = 3) -> dict:
    return {
        "setting": "homo",
        "is_heterogeneous": False,
        "winner_only": bool(winner_only),
        "n1": int(total_bidders),
        "n2": 0,
        "total_bidders": int(total_bidders),
        "cdf_family_type1": "dummy",
        "cdf_family_type2": np.nan,
    }


def _meta_hetero(*, winner_only: bool, n1: int = 2, n2: int = 1) -> dict:
    return {
        "setting": "hetero",
        "is_heterogeneous": True,
        "winner_only": bool(winner_only),
        "n1": int(n1),
        "n2": int(n2),
        "total_bidders": int(n1 + n2),
        "cdf_family_type1": "dummy_type1",
        "cdf_family_type2": "dummy_type2",
    }


def _counterfactual_summary_fixture() -> pd.DataFrame:
    mechanism_values = {
        "switch_to_spa": ("rev_spa_hat", "rev_spa_true", 1.43, 1.45, 0.0004),
        "add_one_type1": ("rev_fpa_cf_add_t1_hat", "rev_fpa_cf_add_t1_true", 1.50, 1.52, 0.0009),
        "add_one_type2": ("rev_fpa_cf_add_t2_hat", "rev_fpa_cf_add_t2_true", 1.57, 1.58, 0.0016),
    }
    mode_shift = {"normalize": 0.0, "pessimistic": -0.01, "optimistic": 0.01}
    records = []
    for l_index, l_value in enumerate((500, 1000, 2000, 4000)):
        context = {
            "scenario_id": "hetero_winner",
            "setting": "hetero_winner",
            "is_heterogeneous": True,
            "winner_only": True,
            "n1": 3,
            "n2": 2,
            "total_bidders": 5,
            "L": l_value,
            "bandwidth_scalar": 1.0,
            "n_sims": 1000,
            "seed_start": 1,
            "seed_end": 1000,
            "theoretical_revenue_error": "",
        }
        for mechanism, (source, true_metric, true_value, mean, variance) in mechanism_values.items():
            for mode, shift in mode_shift.items():
                records.append(
                    {
                        **context,
                        "mechanism": mechanism,
                        "mass_completion": mode,
                        "estimated_metric": f"{source}_{mode}",
                        "estimated_mean": mean + 0.01 * l_index + shift,
                        "estimated_variance": variance,
                        "estimated_n": 1000,
                        "estimated_p5": mean + 0.01 * l_index + shift - 0.05,
                        "estimated_p95": mean + 0.01 * l_index + shift + 0.07,
                        "true_metric": true_metric,
                        "true_value": true_value,
                    }
                )
        for mechanism, source in (
            ("baseline_fpa_structural", "rev_fpa_structural"),
            ("baseline_fpa_observed", "rev_fpa_observed"),
        ):
            records.append(
                {
                    **context,
                    "mechanism": mechanism,
                    "mass_completion": "not_applicable",
                    "estimated_metric": source,
                    "estimated_mean": 1.40,
                    "estimated_variance": 0.0003,
                    "estimated_n": 1000,
                    "estimated_p5": 1.36,
                    "estimated_p95": 1.44,
                    "true_metric": "rev_fpa_true",
                    "true_value": 1.40,
                }
            )
    return pd.DataFrame(records)


class _DummyDGP:
    def sample(self, L, I, seed, **kwargs):
        return np.array([float(seed)], dtype=float)


def test_scenario_runner_adds_counterfactual_context(monkeypatch: pytest.MonkeyPatch) -> None:
    revenue = pd.DataFrame(
        [
            {
                "mechanism": "switch_to_spa",
                "mass_completion": "normalize",
                "estimated_metric": "rev_spa_hat_normalize",
                "estimated_mean": 1.1,
                "estimated_variance": 0.01,
                "estimated_n": 2,
                "estimated_p5": 1.0,
                "estimated_p95": 1.2,
                "true_metric": "rev_spa_true",
                "true_value": 1.2,
            }
        ]
    )
    solver = pd.DataFrame(
        [
            {
                "bidder_type": "type1",
                "mass_completion": "normalize",
                "success_count": 2,
                "attempt_count": 2,
                "preparation_failure_count": 1,
                "success_percentage": 100.0,
            }
        ]
    )

    monkeypatch.setattr(
        scenario_pipeline_module,
        "run_simulation",
        lambda *args, **kwargs: {
            "x": np.array([0.0, 1.0]),
            "curves_by_type": {
                1: {"p5": np.zeros(2), "p50": np.zeros(2), "p95": np.zeros(2), "mean": np.zeros(2)},
                2: {"p5": np.zeros(2), "p50": np.zeros(2), "p95": np.zeros(2), "mean": np.zeros(2)},
            },
            "pointwise_variance_by_type": {1: np.zeros(2), 2: np.zeros(2)},
            "pointwise_bias_by_type": {1: np.zeros(2), 2: np.zeros(2)},
            "pointwise_mse_by_type": {1: np.zeros(2), 2: np.zeros(2)},
            "true_density_grid_by_type": {1: np.zeros(2), 2: np.zeros(2)},
            "counterfactual_revenue_summary": revenue,
            "counterfactual_solver_diagnostics": solver,
            "counterfactual_runs_df": pd.DataFrame(
                [{"seed": 1, "rev_spa_hat_normalize": 1.0, "counterfactual_error": ""}]
            ),
            "theoretical_revenue_error": "",
        },
    )
    result = scenario_runner(
        scenario_id="hetero_winner",
        spec={
            "dgp": _DummyDGP(),
            "make_estimator": lambda: _DummyTwoTypeEstimator(),
            "counterfactual": True,
            "meta": _meta_hetero(winner_only=True),
        },
        L=500,
        bandwidth_scalar=1.0,
        n_sims=2,
        progress_every=0,
    )

    assert result.revenue_summary.loc[0, "scenario_id"] == "hetero_winner"
    assert result.revenue_summary.loc[0, "L"] == 500
    assert result.revenue_summary.loc[0, "estimated_mean"] == 1.1
    assert result.solver_diagnostics.loc[0, "attempt_count"] == 2
    assert result.solver_diagnostics.loc[0, "preparation_failure_count"] == 1
    assert result.counterfactual_estimates.loc[0, "seed"] == 1


class _DummySingleTypeEstimator:
    def fit(self, data, I, bandwidth_scalar=1.0, **kwargs):
        s = float(bandwidth_scalar)
        seed = float(np.asarray(data, dtype=float).reshape(-1)[0])
        self.v_grid = np.array([0.0, 1.0], dtype=float)
        self.f_on_v_grid = np.array([s * seed, s * (seed + 1.0)], dtype=float)
        return self


class _DummyTwoTypeEstimator:
    def fit(self, data, I, bandwidth_scalar=1.0, **kwargs):
        s = float(bandwidth_scalar)
        seed = float(np.asarray(data, dtype=float).reshape(-1)[0])
        self.v_grid = np.array([0.0, 1.0], dtype=float)
        self.f1_on_v_grid = np.array([s * seed, s * (seed + 1.0)], dtype=float)
        self.f2_on_v_grid = np.array([2.0 * s * seed, 2.0 * s * (seed + 1.0)], dtype=float)
        self.f_on_v_grid = self.f1_on_v_grid
        return self


class _DummyZeroTwoTypeEstimator:
    def fit(self, data, I, bandwidth_scalar=1.0, **kwargs):
        del data, I, bandwidth_scalar, kwargs
        self.v_grid = np.array([0.0, 1.0], dtype=float)
        self.f1_on_v_grid = np.zeros(2, dtype=float)
        self.f2_on_v_grid = np.zeros(2, dtype=float)
        self.f_on_v_grid = self.f1_on_v_grid
        return self


class _DummyNegativeTwoTypeEstimator:
    def fit(self, data, I, bandwidth_scalar=1.0, **kwargs):
        del data, I, bandwidth_scalar, kwargs
        self.v_grid = np.array([0.0, 1.0], dtype=float)
        self.f1_on_v_grid = np.array([-0.1, 0.2], dtype=float)
        self.f2_on_v_grid = np.array([0.1, 0.2], dtype=float)
        self.f_on_v_grid = self.f1_on_v_grid
        return self


def test_scenario_runner_builds_one_setting_outputs(tmp_path: Path) -> None:
    spec = {
        "dgp": _DummyDGP(),
        "make_estimator": lambda: _DummySingleTypeEstimator(),
        "fit_kwargs": {"v_grid_min": 0.0, "v_grid_max": 1.0},
        "sample_kwargs": None,
        "true_density": lambda x: np.zeros_like(x, dtype=float),
        "meta": _meta_homo(winner_only=False, total_bidders=3),
    }
    tables = scenario_runner(
        scenario_id="homo_all",
        spec=spec,
        L=200,
        bandwidth_scalar=1.0,
        n_sims=2,
        seed_start=1,
        n_jobs=1,
        progress_every=0,
    )

    assert not tables.summary.empty
    assert not tables.pointwise.empty
    assert not tables.density.empty
    assert set(tables.summary["scenario_id"].dropna().unique().tolist()) == {"homo_all"}
    assert set(tables.pointwise["scenario_id"].dropna().unique().tolist()) == {"homo_all"}
    assert set(tables.density["scenario_id"].dropna().unique().tolist()) == {"homo_all"}


def test_scenario_runner_sets_recovered_counterfactual_to_zero_on_zero_density_mass() -> None:
    spec = {
        "dgp": _DummyDGP(),
        "make_estimator": lambda: _DummyZeroTwoTypeEstimator(),
        "fit_kwargs": {"v_grid_min": 0.0, "v_grid_max": 1.0},
        "sample_kwargs": None,
        "true_density": {1: lambda x: np.zeros_like(x, dtype=float), 2: lambda x: np.zeros_like(x, dtype=float)},
        "meta": _meta_hetero(winner_only=False, n1=2, n2=1),
    }

    tables = scenario_runner(
        scenario_id="hetero_all",
        spec=spec,
        L=200,
        bandwidth_scalar=1.0,
        n_sims=2,
        seed_start=1,
        n_jobs=1,
        progress_every=0,
    )

    assert not tables.summary.empty
    vals = tables.summary["counterfactual_spa_from_recovered_density"].to_numpy(dtype=float)
    assert np.all(vals == 0.0)


def test_scenario_runner_raises_on_negative_density_values() -> None:
    spec = {
        "dgp": _DummyDGP(),
        "make_estimator": lambda: _DummyNegativeTwoTypeEstimator(),
        "fit_kwargs": {"v_grid_min": 0.0, "v_grid_max": 1.0},
        "sample_kwargs": None,
        "true_density": {1: lambda x: np.zeros_like(x, dtype=float), 2: lambda x: np.zeros_like(x, dtype=float)},
        "meta": _meta_hetero(winner_only=False, n1=2, n2=1),
    }

    with pytest.raises(ValueError, match="negative values"):
        scenario_runner(
            scenario_id="hetero_all",
            spec=spec,
            L=200,
            bandwidth_scalar=1.0,
            n_sims=2,
            seed_start=1,
            n_jobs=1,
            progress_every=0,
        )


def test_scenario_runner_requires_explicit_meta() -> None:
    spec = {
        "dgp": _DummyDGP(),
        "make_estimator": lambda: _DummySingleTypeEstimator(),
        "fit_kwargs": {"v_grid_min": 0.0, "v_grid_max": 1.0},
        "sample_kwargs": None,
        "true_density": lambda x: np.zeros_like(x, dtype=float),
    }
    try:
        scenario_runner(
            scenario_id="homo_all",
            spec=spec,
            L=200,
            bandwidth_scalar=1.0,
            n_sims=2,
            seed_start=1,
            n_jobs=1,
            progress_every=0,
        )
    except ValueError as exc:
        assert "meta" in str(exc)
    else:
        raise AssertionError("Expected ValueError when scenario spec has no explicit meta.")


def test_scenario_orchestrator_writes_csv_outputs(tmp_path: Path) -> None:
    scenario_specs = {
        "homo_all": {
            "dgp": _DummyDGP(),
            "make_estimator": lambda: _DummySingleTypeEstimator(),
            "fit_kwargs": {"v_grid_min": 0.0, "v_grid_max": 1.0},
            "sample_kwargs": None,
            "true_density": lambda x: np.zeros_like(x, dtype=float),
            "meta": _meta_homo(winner_only=False, total_bidders=3),
        },
        "hetero_all": {
            "dgp": _DummyDGP(),
            "make_estimator": lambda: _DummyTwoTypeEstimator(),
            "fit_kwargs": {"v_grid_min": 0.0, "v_grid_max": 1.0},
            "sample_kwargs": None,
            "true_density": {1: lambda x: np.zeros_like(x, dtype=float), 2: lambda x: np.zeros_like(x, dtype=float)},
            "meta": _meta_hetero(winner_only=False, n1=2, n2=1),
        },
    }

    result = scenario_orchestrator(
        scenario_specs=scenario_specs,
        l_values=[200, 400],
        bandwidth_factors=[0.5, 1.0],
        n_sims=2,
        seed_start=1,
        n_jobs=1,
        progress_every=0,
        analysis_root=tmp_path,
        raw_batch_dir=tmp_path / "raw",
    )

    assert result.summary_csv is not None
    assert result.summary_csv.exists()
    assert result.pointwise_csv is not None
    assert result.pointwise_csv.exists()
    assert result.density_csv is not None
    assert result.density_csv.exists()
    summary_from_csv = pd.read_csv(result.summary_csv)
    assert not summary_from_csv.empty
    assert set(
        [
            "scenario_id",
            "type_label",
            "L",
            "bandwidth_scalar",
            "mean_variance",
            "mean_bias",
            "mean_abs_bias",
            "mean_mse",
            "weighted_mean_variance",
            "weighted_mean_bias",
            "weighted_mean_abs_bias",
            "weighted_mean_mse",
            "median_trim_pseudo_low_raw",
            "median_trim_pseudo_high_raw",
            "median_trim_pseudo_low_padded",
            "median_trim_pseudo_high_padded",
        ]
    ).issubset(set(summary_from_csv.columns))
    assert "counterfactual_spa_normalize_empirical_mean" not in summary_from_csv.columns


def test_render_diagnostics_from_csv_outputs(tmp_path: Path) -> None:
    scenario_specs = {
        "homo_all": {
            "dgp": _DummyDGP(),
            "make_estimator": lambda: _DummySingleTypeEstimator(),
            "fit_kwargs": {"v_grid_min": 0.0, "v_grid_max": 1.0},
            "sample_kwargs": None,
            "true_density": lambda x: np.zeros_like(x, dtype=float),
            "meta": _meta_homo(winner_only=False, total_bidders=3),
        },
        "hetero_all": {
            "dgp": _DummyDGP(),
            "make_estimator": lambda: _DummyTwoTypeEstimator(),
            "fit_kwargs": {"v_grid_min": 0.0, "v_grid_max": 1.0},
            "sample_kwargs": None,
            "true_density": {1: lambda x: np.zeros_like(x, dtype=float), 2: lambda x: np.zeros_like(x, dtype=float)},
            "meta": _meta_hetero(winner_only=False, n1=2, n2=1),
        },
    }

    result = scenario_orchestrator(
        scenario_specs=scenario_specs,
        l_values=[200],
        bandwidth_factors=[0.5, 1.0],
        n_sims=2,
        seed_start=1,
        n_jobs=1,
        progress_every=0,
        analysis_root=tmp_path,
        raw_batch_dir=tmp_path / "raw",
    )

    assert result.summary_csv is not None
    assert result.summary_csv.exists()
    assert result.pointwise_csv is not None
    assert result.pointwise_csv.exists()
    assert result.density_csv is not None
    assert result.density_csv.exists()
    summary_from_csv = pd.read_csv(result.summary_csv)
    pointwise_from_csv = pd.read_csv(result.pointwise_csv)
    density_from_csv = pd.read_csv(result.density_csv)
    assert not summary_from_csv.empty
    assert not pointwise_from_csv.empty
    assert not density_from_csv.empty
    assert set(
        [
            "scenario_id",
            "type_label",
            "L",
            "bandwidth_scalar",
            "pseudo_value",
            "true_density",
            "bias",
            "variance",
            "mse",
            "median_trim_pseudo_low_raw",
            "median_trim_pseudo_high_raw",
            "median_trim_pseudo_low_padded",
            "median_trim_pseudo_high_padded",
        ]
    ).issubset(set(pointwise_from_csv.columns))

    assert set(
        [
            "scenario_id",
            "type_label",
            "L",
            "bandwidth_scalar",
            "pseudo_value",
            "density_p5",
            "density_median",
            "density_mean",
            "density_p95",
            "true_density",
            "median_trim_pseudo_low_raw",
            "median_trim_pseudo_high_raw",
            "median_trim_pseudo_low_padded",
            "median_trim_pseudo_high_padded",
        ]
    ).issubset(set(density_from_csv.columns))
    assert "weighted_mean_mse" in summary_from_csv.columns
    assert "bandwidth_scalar" in summary_from_csv.columns
    assert "setting" in summary_from_csv.columns
    assert "n1" in summary_from_csv.columns
    assert "n2" in summary_from_csv.columns
    assert "cdf_family_type1" in summary_from_csv.columns
    assert "counterfactual_spa_from_recovered_density" in summary_from_csv.columns
    assert "empirical_avg_winning_bid_mean" in summary_from_csv.columns
    assert "empirical_type1_win_share_mean" in summary_from_csv.columns
    assert "empirical_type1_win_share_variance" in summary_from_csv.columns
    assert "rev_spa_true" not in summary_from_csv.columns
    assert "density_median" in density_from_csv.columns
    assert "mse" in pointwise_from_csv.columns
    assert "weighted_mean_mse" in summary_from_csv.columns
    replot_dir = tmp_path / "replot_from_tables"
    density_paths = plot_densities(
        density_table=result.density_csv,
        output_dir=replot_dir / "density",
        include_mean_density=True,
    )
    pointwise_paths = plot_pointwise_metrics_by_sample_size(
        pointwise_table=result.pointwise_csv,
        output_dir=replot_dir / "pointwise_by_l",
    )
    by_bw_paths = plot_pointwise_metrics_by_bandwidth(
        pointwise_table=result.pointwise_csv,
        output_dir=replot_dir / "pointwise_by_bw",
    )
    weighted_paths = plot_weighted_metrics_by_bandwidth(
        summary_table=result.summary_csv,
        output_dir=replot_dir / "weighted",
    )
    assert len(pointwise_paths) > 0
    assert len(density_paths) > 0
    assert len(by_bw_paths) > 0
    assert len(weighted_paths) > 0
    for path in pointwise_paths + density_paths + by_bw_paths + weighted_paths:
        assert path.exists()
        assert path.suffix == ".png"


def test_scenario_orchestrator_supports_staged_plot_workflow(tmp_path: Path) -> None:
    scenario_specs = {
        "homo_all": {
            "dgp": _DummyDGP(),
            "make_estimator": lambda: _DummySingleTypeEstimator(),
            "fit_kwargs": {"v_grid_min": 0.0, "v_grid_max": 1.0},
            "sample_kwargs": None,
            "true_density": lambda x: np.zeros_like(x, dtype=float),
            "meta": _meta_homo(winner_only=False, total_bidders=3),
        },
        "hetero_all": {
            "dgp": _DummyDGP(),
            "make_estimator": lambda: _DummyTwoTypeEstimator(),
            "fit_kwargs": {"v_grid_min": 0.0, "v_grid_max": 1.0},
            "sample_kwargs": None,
            "true_density": {1: lambda x: np.zeros_like(x, dtype=float), 2: lambda x: np.zeros_like(x, dtype=float)},
            "meta": _meta_hetero(winner_only=False, n1=2, n2=1),
        },
    }

    computed = scenario_orchestrator(
        scenario_specs=scenario_specs,
        l_values=[200],
        bandwidth_factors=[0.5, 1.0],
        n_sims=2,
        seed_start=1,
        n_jobs=1,
        progress_every=0,
        analysis_root=tmp_path / "tables",
        raw_batch_dir=tmp_path / "raw",
        stage="compute",
    )
    assert computed.summary_csv is None
    assert len(list((tmp_path / "raw").rglob("*.npz"))) == 4

    result = scenario_orchestrator(
        scenario_specs=scenario_specs,
        l_values=[200],
        bandwidth_factors=[0.5, 1.0],
        n_sims=2,
        seed_start=1,
        n_jobs=1,
        progress_every=0,
        analysis_root=tmp_path / "tables",
        raw_batch_dir=tmp_path / "raw",
        stage="analyze",
    )

    assert result.summary_csv is not None
    assert result.summary_csv.exists()
    assert result.pointwise_csv is not None
    assert result.pointwise_csv.exists()
    assert result.density_csv is not None
    assert result.density_csv.exists()
    summary_from_csv = pd.read_csv(result.summary_csv)
    pointwise_from_csv = pd.read_csv(result.pointwise_csv)
    density_from_csv = pd.read_csv(result.density_csv)
    assert not summary_from_csv.empty
    assert not pointwise_from_csv.empty
    assert not density_from_csv.empty

    counterfactual_csv, counterfactual_paths = plot_counterfactual_diagnostics(
        summary_table=result.summary_csv,
        output_dir=tmp_path / "counterfactual",
    )
    assert counterfactual_csv is None
    assert counterfactual_paths == []

    plot_dir = tmp_path / "plots"
    density_paths = plot_densities(
        density_table=result.density_csv,
        output_dir=plot_dir / "density",
        include_mean_density=True,
    )
    pointwise_paths = plot_pointwise_metrics_by_sample_size(
        pointwise_table=result.pointwise_csv,
        output_dir=plot_dir / "pointwise",
    )
    weighted_paths = plot_weighted_metrics_by_bandwidth(
        summary_table=result.summary_csv,
        output_dir=plot_dir / "weighted",
    )

    assert len(density_paths) > 0
    assert len(pointwise_paths) > 0
    assert len(weighted_paths) > 0
    for path in density_paths + pointwise_paths + weighted_paths:
        assert path.exists()
        assert path.suffix == ".png"


def test_plot_counterfactual_diagnostics_writes_combined_all_mechanism_figure(tmp_path: Path) -> None:
    summary_df = _counterfactual_summary_fixture()
    summary_csv, plot_paths = plot_counterfactual_diagnostics(summary_df, output_dir=tmp_path)
    assert summary_csv is not None
    assert summary_csv.exists()
    assert any(path.name.startswith("counterfactual_all_mechanisms_") for path in plot_paths)
    assert any("_mass_pessimistic" in path.name for path in plot_paths)
    assert any("_mass_optimistic" in path.name for path in plot_paths)
    for path in plot_paths:
        assert path.exists()
        assert path.suffix == ".png"


def test_plot_counterfactual_diagnostics_omits_plot_titles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from matplotlib.axes import Axes

    title_calls: list[str] = []
    original_set_title = Axes.set_title

    def _record_set_title(self, label, *args, **kwargs):
        title_calls.append(str(label))
        return original_set_title(self, label, *args, **kwargs)

    monkeypatch.setattr(Axes, "set_title", _record_set_title)

    plot_counterfactual_diagnostics(_counterfactual_summary_fixture(), output_dir=tmp_path)

    assert title_calls == []
