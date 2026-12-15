import numpy as np
import pandas as pd
import pytest

from heterogeneous_auctions.simulation import simulation_runner as runner


def test_spa_completions_and_normalized_fpa_use_separate_configs(monkeypatch):
    seen = {}

    def baseline(estimator, data, config):
        seen["baseline"] = config
        return {"rev_fpa_structural": 1.0, "rev_fpa_observed": 1.0}

    def revenue_target(name, prefix):
        def compute(estimator, data, config):
            seen[name] = config
            return {f"{prefix}_{mode}": 1.2 for mode in config["mass_completion_modes"]}
        return compute

    monkeypatch.setattr(runner, "baseline_revenues", baseline)
    monkeypatch.setattr(runner, "counterfactual_spa", revenue_target("spa", "rev_spa_hat"))
    monkeypatch.setattr(runner, "counterfactual_add_type1", revenue_target("type1", "rev_fpa_cf_add_t1_hat"))
    monkeypatch.setattr(runner, "counterfactual_add_type2", revenue_target("type2", "rev_fpa_cf_add_t2_hat"))
    config = {
        "mass_completion_modes": ["pessimistic", "optimistic"],
        "fpa_mass_completion_modes": ["normalize"],
        "interior_inference_region": [0.9, 2.1],
    }

    row = runner._compute_counterfactual_row(object(), None, 7, config)

    assert seen["spa"]["mass_completion_modes"] == ["pessimistic", "optimistic"]
    assert seen["spa"]["interior_inference_region"] == [0.9, 2.1]
    for target in ("baseline", "type1", "type2"):
        assert seen[target]["mass_completion_modes"] == ["normalize"]
        assert "interior_inference_region" not in seen[target]
    assert config["interior_inference_region"] == [0.9, 2.1]
    assert row["counterfactual_error"] == ""
    summary = runner.build_counterfactual_revenue_summary(pd.DataFrame([row]), {})
    assert set(summary.loc[summary.mechanism == "switch_to_spa", "mass_completion"]) == {
        "pessimistic", "optimistic"
    }
    assert set(summary.loc[summary.mechanism.str.startswith("add_one"), "mass_completion"]) == {
        "normalize"
    }


def test_failed_targets_keep_only_their_requested_completion_columns(monkeypatch):
    def fail(estimator, data, config):
        raise ValueError("unavailable")

    for name in ("counterfactual_spa", "counterfactual_add_type1", "counterfactual_add_type2"):
        monkeypatch.setattr(runner, name, fail)
    row = runner._compute_counterfactual_row(
        object(), None, 1,
        {
            "counterfactual_targets": ["spa", "add_type1", "add_type2"],
            "mass_completion_modes": ["pessimistic", "optimistic"],
            "fpa_mass_completion_modes": ["normalize"],
        },
    )
    assert np.isnan(row["rev_spa_hat_pessimistic"])
    assert np.isnan(row["rev_spa_hat_optimistic"])
    for type_id in (1, 2):
        assert np.isnan(row[f"rev_fpa_cf_add_t{type_id}_hat_normalize"])
        assert f"rev_fpa_cf_add_t{type_id}_hat_pessimistic" not in row
    assert "rev_spa_hat_normalize" not in row


def test_fpa_mode_override_is_optional_and_validated():
    common = {"mass_completion_modes": ["pessimistic"], "interior_inference_region": [0.9, 2.1]}
    assert runner._fpa_counterfactual_config(common) == common
    with pytest.raises(ValueError, match="Unknown mass completion mode"):
        runner._fpa_counterfactual_config({"fpa_mass_completion_modes": ["invalid"]})


@pytest.mark.parametrize("two_types", [False, True])
def test_runner_computes_density_errors_on_exact_dgp_support(two_types):
    class DGP:
        a, b = 0.05, 0.95

        def sample(self, L, I, seed, **kwargs):
            return np.array([seed], dtype=float)

    class Estimator:
        def fit(self, data, I, **kwargs):
            self.v_grid = np.array([-1.0, 0.0, 0.5, 1.0, 2.0])
            self.f_on_v_grid = np.full(5, 2.0)
            if two_types:
                self.f1_on_v_grid = self.f_on_v_grid
                self.f2_on_v_grid = np.full(5, 3.0)

    def true_pdf(x):
        return np.where((x >= 0.05) & (x <= 0.95), 1.0 / 0.9, 0.0)

    result = runner.run_simulation(
        DGP(), Estimator, L=2, I=2, n_sims=2, n_jobs=1, progress_every=0,
        true_density={1: true_pdf, 2: true_pdf} if two_types else true_pdf,
    )
    metrics_by_type = result["full_support_metrics_by_type"] if two_types else {1: result["full_support_metrics"]}
    for type_id, metrics in metrics_by_type.items():
        error = (type_id + 1.0) - 1.0 / 0.9
        assert metrics["integrated_mse"] == pytest.approx(0.9 * error**2)
        assert metrics["weighted_mean_mse"] == pytest.approx(error**2)
        assert metrics["weighted_mean_variance"] == pytest.approx(0.0)
