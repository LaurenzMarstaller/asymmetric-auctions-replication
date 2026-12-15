from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from heterogeneous_auctions.simulation import counterfactuals_from_fit as cf
from heterogeneous_auctions.simulation import simulation_runner as runner
from heterogeneous_auctions.simulation.raw_batches import read_raw_batch, write_raw_batch
from heterogeneous_auctions.simulation.scenario_metrics import (
    COUNTERFACTUAL_REVENUE_COLUMNS,
    COUNTERFACTUAL_TARGETS,
    counterfactual_estimate_table,
)


def _context():
    return dict(scenario_id="hetero_winner_spa", setting="hetero_winner_spa",
                is_heterogeneous=True, winner_only=True, n1=3, n2=2,
                total_bidders=5, L=5000, bandwidth_scalar=1.0)


def _wide_row(seed=1):
    row = dict(seed=seed, shared_normalized_primitives=True, baseline_n1=3, baseline_n2=2,
               rev_fpa_structural=1.1, rev_fpa_observed=1.2,
               rev_fpa_cf_add_t1_hat_normalize=1.3, rev_fpa_cf_add_t2_hat_normalize=1.4,
               counterfactual_error="")
    for prefix in ("rev_spa_hat", "rev_spa_cf_add_t1_hat", "rev_spa_cf_add_t2_hat"):
        for mode, value in (("normalize", 1.2), ("pessimistic", 1.0), ("optimistic", 1.4)):
            row[f"{prefix}_{mode}"] = value
    for metric in [name for name in row if name.startswith("rev_")]:
        row[f"{metric}_status"] = "ok"
        row[f"{metric}_error"] = ""
    return row


def test_shared_suite_dispatch_preserves_seed_and_validates_targets(monkeypatch):
    seen = {}

    def suite(fit_result, data, config):
        seen.update(config)
        return _wide_row()

    monkeypatch.setattr(cf, "compute_counterfactual_suite", suite)
    row = runner._compute_counterfactual_row(
        SimpleNamespace(n1=3, n2=2), None, 19,
        {"shared_normalized_primitives": True, "counterfactual_targets": "spa_add_type1",
         "mass_completion_modes": ["normalize", "optimistic", "normalize"]},
    )
    assert row["seed"] == 19
    assert row["shared_normalized_primitives"] is True
    assert seen["counterfactual_targets"] == ["spa_add_type1"]
    assert seen["mass_completion_modes"] == ["normalize", "optimistic"]
    with pytest.raises(ValueError, match="normalized FPA only"):
        runner._compute_counterfactual_row(
            SimpleNamespace(n1=3, n2=2), None, 1,
            {"shared_normalized_primitives": True, "fpa_mass_completion_modes": ["optimistic"]},
        )


def test_new_results_survive_raw_batch_and_keep_failures_target_specific(tmp_path):
    row = _wide_row()
    failed = "rev_spa_cf_add_t1_hat_pessimistic"
    row[failed] = np.nan
    row[failed + "_status"] = "failed"
    row[failed + "_error"] = "fixed interval unavailable"
    row["counterfactual_error"] = failed + ": fixed interval unavailable"
    path = tmp_path / "batch.npz"
    write_raw_batch(path, [{"seed": 1, "x": np.array([0.0, 1.0]),
                           "y": np.ones((2, 2)), "counterfactual_row": row}],
                    run_configuration_hash="new-counterfactual-revision")
    saved = read_raw_batch(path, expected_configuration_hash="new-counterfactual-revision")[0]
    table = counterfactual_estimate_table(pd.DataFrame([saved["counterfactual_row"]]), _context())
    assert len(table) == 13  # Twelve fitted targets plus observed FPA.
    assert table["estimated_metric"].is_unique
    assert table["estimate_status"].value_counts().to_dict() == {"ok": 12, "failed": 1}
    failed_row = table.loc[table.estimated_metric == failed].iloc[0]
    assert failed_row.target_error == "fixed interval unavailable"
    assert (failed_row.counterfactual_n1, failed_row.counterfactual_n2) == (4, 2)
    assert failed_row.auction_format == "SPA"
    assert table.loc[table.estimate_status == "ok", "target_error"].eq("").all()
    baseline = table.loc[table.estimated_metric == "rev_fpa_structural"].iloc[0]
    assert baseline.mass_completion == "normalize"
    assert baseline.composition == "baseline"
    summary = runner.build_counterfactual_revenue_summary(pd.DataFrame([row]), {})
    failed_summary = summary.loc[summary.estimated_metric == failed].iloc[0]
    assert (failed_summary.attempted_n, failed_summary.estimated_n, failed_summary.failed_n) == (1, 0, 1)
    assert failed_summary.valid_share == 0


def test_summary_labels_oracle_and_completion_references_separately():
    row = _wide_row()
    # A stale finite value must not count as valid if its explicit status failed.
    row["rev_fpa_structural_status"] = "failed"
    row["rev_fpa_structural_error"] = "solver failed"
    theory = {"rev_spa_true": 1.3, "rev_spa_true_pessimistic": 1.0,
              "rev_spa_true_optimistic": 1.5, "rev_fpa_true": 1.25}
    summary = runner.build_counterfactual_revenue_summary(pd.DataFrame([row]), theory)
    baseline = summary.loc[summary.estimated_metric == "rev_fpa_structural"].iloc[0]
    assert baseline.estimated_n == 0 and np.isnan(baseline.estimated_mean)
    normalized = summary.loc[summary.estimated_metric == "rev_spa_hat_normalize"].iloc[0]
    assert normalized.reference_kind == "full_support_oracle"
    assert normalized.true_value == 1.3
    pessimistic = summary.loc[summary.estimated_metric == "rev_spa_hat_pessimistic"].iloc[0]
    assert pessimistic.reference_kind == "population_spa_completion"
    assert pessimistic.true_metric == "rev_spa_true_pessimistic"
    assert pessimistic.true_value == 1.0

    theory["rev_spa_true_normalized_fixed_b1"] = 1.35
    normalized = runner.build_counterfactual_revenue_summary(pd.DataFrame([row]), theory)
    normalized = normalized.loc[normalized.estimated_metric == "rev_spa_hat_normalize"].iloc[0]
    assert normalized.reference_kind == "population_normalized_fixed_B1"
    assert normalized.true_value == 1.35
    assert normalized.oracle_metric == "rev_spa_true" and normalized.oracle_value == 1.3


def _uniform_dgp():
    distribution = SimpleNamespace(F=lambda x: np.clip(np.asarray(x), 0.0, 1.0),
                                   pdf=lambda x: np.ones_like(np.asarray(x), dtype=float))
    return SimpleNamespace(a=0.0, b=1.0, n1=3, n2=2, dgp1=distribution, dgp2=distribution)


def test_reference_columns_survive_the_production_csv_schema(tmp_path):
    from heterogeneous_auctions.simulation.scenario_pipeline import _write_table

    summary = runner.build_counterfactual_revenue_summary(pd.DataFrame([_wide_row()]), {
        "rev_spa_true": 1.3, "rev_spa_true_normalized_fixed_b1": 1.35,
        "rev_spa_true_pessimistic": 1.0, "rev_spa_true_optimistic": 1.5,
    })
    summary = summary.assign(**_context(), n_sims=1, seed_start=1, seed_end=1,
                             theoretical_revenue_error="")
    path = tmp_path / "counterfactual_summary.csv"
    _write_table(summary, path, COUNTERFACTUAL_REVENUE_COLUMNS)
    restored = pd.read_csv(path).set_index("estimated_metric")
    row = restored.loc["rev_spa_hat_normalize"]
    assert row.true_value == 1.35 and row.oracle_value == 1.3
    assert row.reference_kind == "population_normalized_fixed_B1"
    assert restored.loc["rev_spa_hat_pessimistic", "oracle_value"] == 1.3


def test_population_spa_entry_oracles_and_completion_targets_match_analytic_uniform():
    lower, upper = 0.2, 0.8
    theory = runner._compute_theoretical_revenues(
        _uniform_dgp(), grid_size=1001,
        counterfactual_targets=["spa", "spa_add_type1", "spa_add_type2"],
        counterfactual_config={"interior_inference_region": [lower, upper]},
    )
    for metric, count in (("rev_spa_true", 5), ("rev_spa_cf_add_t1_true", 6),
                          ("rev_spa_cf_add_t2_true", 6)):
        def survival(v):
            return 1 - count * v**(count - 1) + (count - 1) * v**count

        def integral(v):
            return v - v**count + (count - 1) / (count + 1) * v**(count + 1)

        interior = integral(upper) - integral(lower)
        pessimistic = lower * survival(lower) + interior
        optimistic = lower + interior + (1 - upper) * survival(upper)
        assert theory[metric] == pytest.approx((count - 1) / (count + 1), abs=2e-6)
        assert theory[metric + "_pessimistic"] == pytest.approx(pessimistic, abs=1e-10)
        assert theory[metric + "_optimistic"] == pytest.approx(optimistic, abs=1e-10)
        assert pessimistic <= theory[metric] <= optimistic
    assert theory["theoretical_revenue_error"] == ""


def test_normalized_reference_uses_estimation_grid_without_changing_oracle_grid():
    dgp = _uniform_dgp()
    dgp.bidOne = dgp.bidTwo = lambda v: 0.8 * np.asarray(v)
    estimation_grid = np.linspace(-0.1, 1.1, 151)
    config = {"shared_normalized_primitives": True, "normalization_smoothing_passes": 1,
              "normalization_quantile_trim": 0.001, "trim_mass_epsilon": 1e-5}
    theory = runner._compute_theoretical_revenues(
        dgp, grid_size=1001, counterfactual_targets=["spa"],
        counterfactual_config=config, bid_interior_bounds=(0.16, 0.64),
        normalization_reference_grid=estimation_grid,
    )
    expected, errors = runner._population_normalized_revenues(
        dgp, v_grid=estimation_grid, bid_bounds=(0.16, 0.64), targets=["spa"], config=config,
    )
    assert not errors and not theory["theoretical_revenue_error"]
    assert theory["rev_spa_true"] == pytest.approx(2 / 3, abs=2e-6)
    assert theory["rev_spa_true_normalized_fixed_b1"] == expected["rev_spa_true_normalized_fixed_b1"]
    diagnostics = theory["normalized_reference_diagnostics"]
    assert diagnostics["grid_size"] == len(estimation_grid)
    np.testing.assert_allclose(diagnostics["input_grid_bounds"], [-0.1, 1.1])


def test_shared_fpa_oracles_preserve_full_support_and_reuse_the_prepared_primitives(monkeypatch):
    sentinel = object()
    seen = []

    def prepare(v_grid, f1, f2, *, config):
        assert config["normalization_smoothing_passes"] == 0
        assert config["normalization_quantile_trim"] == 0
        assert config["trim_mass_epsilon"] == 0
        assert config["trim_density_floor"] == 0
        assert (v_grid[0], v_grid[-1]) == (0, 1)
        return sentinel

    def evaluate(primitives, *, n1, n2, config):
        assert primitives is sentinel
        seen.append((n1, n2))
        return 0.75, {"converged": True}

    monkeypatch.setattr(cf, "prepare_shared_normalized_primitives", prepare)
    monkeypatch.setattr(cf, "evaluate_shared_normalized_fpa", evaluate)
    theory = runner._compute_theoretical_revenues(
        _uniform_dgp(), grid_size=100,
        counterfactual_targets=["add_type1", "add_type2"],
        counterfactual_config={"shared_normalized_primitives": True},
    )
    assert seen == [(4, 2), (3, 3)]
    assert theory["rev_fpa_cf_add_t1_true"] == theory["rev_fpa_cf_add_t2_true"] == 0.75
    assert theory["theoretical_revenue_error"] == ""


def test_fixed_b1_population_references_use_conditional_density_and_same_economy(monkeypatch):
    dgp = _uniform_dgp()
    dgp.bidOne = dgp.bidTwo = lambda v: 0.8 * np.asarray(v)
    fingerprints, counts = [], []

    def evaluate(primitives, *, n1, n2, config):
        fingerprints.append(primitives.diagnostics["fingerprint"])
        counts.append((n1, n2))
        return 0.55, {"converged": True}

    monkeypatch.setattr(cf, "evaluate_shared_normalized_fpa", evaluate)
    references, errors = runner._population_normalized_revenues(
        dgp, v_grid=np.linspace(0, 1, 10001), bid_bounds=(0.16, 0.64),
        targets=COUNTERFACTUAL_TARGETS,
        config={"normalization_smoothing_passes": 0, "normalization_quantile_trim": 0,
                "trim_mass_epsilon": 0,
                "trim_density_floor": 0},
    )
    assert errors == []
    assert counts == [(3, 2), (4, 2), (3, 3)]
    assert len(set(fingerprints)) == 1
    # Uniform values restricted to [0.2,0.8]: E[V_(N-1)] = .2 + .6*(N-1)/(N+1).
    assert references["rev_spa_true_normalized_fixed_b1"] == pytest.approx(0.6, abs=1e-4)
    assert references["rev_spa_cf_add_t1_true_normalized_fixed_b1"] == pytest.approx(0.2 + 0.6*5/7, abs=1e-4)
    assert references["rev_spa_cf_add_t2_true_normalized_fixed_b1"] == references["rev_spa_cf_add_t1_true_normalized_fixed_b1"]
    np.testing.assert_allclose(references["normalized_reference_diagnostics"]["population_value_intervals"],
                               [[0.2, 0.8], [0.2, 0.8]], atol=1e-12)
