from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from heterogeneous_auctions.simulation import counterfactuals_from_fit as cf


class UniformCDF:
    def __init__(self, grid):
        self.value_nodes = grid
        self.reliable_bounds = (0.05, 2.5)

    def cdf(self, x):
        return np.clip((np.asarray(x) - 0.05) / 2.45, 0.0, 1.0)


def make_fit():
    v = np.linspace(0.05, 2.5, 1001)
    return SimpleNamespace(
        v_grid=v, f1_on_v_grid=np.ones_like(v) / 2.45,
        f2_on_v_grid=np.ones_like(v) / 2.45,
        n1=3, n2=2, winner_only=True,
        primitive_cdf_by_type={1: UniformCDF(v), 2: UniformCDF(v)},
        reliable_value_bounds_by_type={1: (0.05, 2.5), 2: (0.05, 2.5)},
    )


def config(**kwargs):
    return {
        "counterfactual_targets": ["baseline", "spa", "add_type1", "add_type2", "spa_add_type1", "spa_add_type2"],
        "mass_completion_modes": ["normalize", "pessimistic", "optimistic"],
        "interior_inference_region": [0.9, 2.1],
        "normalization_smoothing_passes": 0,
        "normalization_quantile_trim": 0.0,
        "trim_mass_epsilon": 0.0, "trim_density_floor": 0.0,
        **kwargs,
    }


def test_normalization_default_preserves_density_shape_without_extra_smoothing():
    v = np.linspace(0.05, 2.5, 1001)
    raw = np.ones_like(v)
    raw[600] = 50.0
    cfg = {"normalization_quantile_trim": 0, "trim_mass_epsilon": 0, "trim_density_floor": 0}
    plain = cf.prepare_shared_normalized_primitives(v, raw, raw, config=cfg)
    expected = cf.normalize_pdf_on_grid(v, raw)
    np.testing.assert_allclose(plain.f1_pdf, expected, rtol=1e-14)
    np.testing.assert_allclose(plain.f2_pdf, expected, rtol=1e-14)
    assert plain.diagnostics["smoothing_passes"] == 0
    assert plain.diagnostics["representation"] == "shared_normalized_density"
    smoothed = cf.prepare_shared_normalized_primitives(
        v, raw, raw, config={**cfg, "normalization_smoothing_passes": 1},
    )
    assert smoothed.f1_pdf[600] < plain.f1_pdf[600] / 2
    assert smoothed.diagnostics["fingerprint"] != plain.diagnostics["fingerprint"]


def test_uniform_shared_mechanisms_match_analytic_revenue():
    fit = make_fit()
    primitives = cf.prepare_shared_normalized_primitives(
        fit.v_grid, fit.f1_on_v_grid, fit.f2_on_v_grid, config=config(),
    )
    entry = []
    for n1, n2 in ((3, 2), (4, 2), (3, 3)):
        n = n1 + n2
        expected = 0.05 + 2.45 * (n - 1) / (n + 1)
        spa = cf.expected_spa_revenue_two_types_from_cdfs(
            primitives.v_grid, primitives.cdf1, primitives.cdf2, n1, n2,
        )
        fpa, diagnostics = cf.evaluate_shared_normalized_fpa(primitives, n1=n1, n2=n2)
        assert spa == pytest.approx(expected, abs=2e-6)
        # Exact uniform strategies and polynomial pushforward integration.
        assert fpa == pytest.approx(expected, abs=1e-8)
        assert diagnostics["converged"]
        assert diagnostics["max_grid_profit_regret"] < 1e-7
        if n == 6:
            entry.append(fpa)
    assert entry[0] == pytest.approx(entry[1], abs=1e-10)


def test_all_twelve_targets_share_one_preparation_and_keep_original_counts(monkeypatch):
    fit = make_fit()
    seen = []
    original_prepare = cf.prepare_shared_normalized_primitives

    def prepare(*args, **kwargs):
        result = original_prepare(*args, **kwargs)
        seen.append(result)
        return result

    counts = []

    def fpa(primitives, *, n1, n2, config=None):
        assert primitives is seen[0]
        counts.append((n1, n2))
        return 1.0, {"converged": True, "first_attempt_succeeded": True}

    original_spa = cf.expected_spa_revenue_two_types_from_cdfs

    def spa(v, F1, F2, n1, n2):
        assert v is seen[0].v_grid and F1 is seen[0].cdf1 and F2 is seen[0].cdf2
        return original_spa(v, F1, F2, n1, n2)

    monkeypatch.setattr(cf, "prepare_shared_normalized_primitives", prepare)
    monkeypatch.setattr(cf, "evaluate_shared_normalized_fpa", fpa)
    monkeypatch.setattr(cf, "expected_spa_revenue_two_types_from_cdfs", spa)
    out = cf.compute_counterfactual_suite(fit, data=pd.DataFrame({"winning_bid": [0.7, 0.9]}), config=config())
    assert len(seen) == 1
    assert counts == [(3, 2), (4, 2), (3, 3)]
    assert (fit.n1, fit.n2) == (3, 2)
    assert out["rev_fpa_observed"] == pytest.approx(0.8)
    statuses = [value for key, value in out.items() if key.endswith("_status")]
    assert len(statuses) == 13  # Twelve calculations plus observed revenue.
    assert set(statuses) == {"ok"}
    for stem in ("rev_spa_hat", "rev_spa_cf_add_t1_hat", "rev_spa_cf_add_t2_hat"):
        assert out[stem + "_pessimistic"] <= out[stem + "_optimistic"]
    for mode in ("normalize", "pessimistic", "optimistic"):
        assert out["rev_spa_cf_add_t1_hat_" + mode] >= out["rev_spa_hat_" + mode]
        assert out["rev_spa_cf_add_t2_hat_" + mode] >= out["rev_spa_hat_" + mode]


def test_fixed_solver_integrates_exact_inputs_and_only_retries_numerics(monkeypatch):
    from heterogeneous_auctions.simulation import asymmetric_fpa_bidding as bidding

    fit = make_fit()
    p = cf.prepare_shared_normalized_primitives(fit.v_grid, fit.f1_on_v_grid, fit.f2_on_v_grid, config=config())
    calls = []

    def solver(**kwargs):
        calls.append(kwargs)
        np.testing.assert_allclose(kwargs["pdf1"](p.v_grid), p.f1_pdf)
        np.testing.assert_allclose(kwargs["pdf2"](p.v_grid), p.f2_pdf)
        assert kwargs["cdf1"] is p.cdf1 and kwargs["cdf2"] is p.cdf2
        def beta(v):
            return 0.05 + 0.8 * (np.asarray(v) - 0.05)
        return beta, beta, {"converged": len(calls) > 1, "iterations": 2, "history_max_delta_b": [1e-10]}

    def integrate(v, f1, f2, beta1, beta2, n1, n2, *, strategy_tolerance):
        assert v is p.v_grid and f1 is p.f1_pdf and f2 is p.f2_pdf
        assert strategy_tolerance == 1e-5
        return 1.2

    monkeypatch.setattr(bidding, "solve_fpa_two_groups", solver)
    monkeypatch.setattr(cf, "expected_fpa_revenue_two_types_from_value_pdfs_and_strategies", integrate)
    revenue, diag = cf.evaluate_shared_normalized_fpa(p, n1=3, n2=2)
    assert revenue == 1.2 and diag["attempt"] == 2
    assert calls[0]["n_grid"] != calls[1]["n_grid"]


def test_failed_fpa_never_becomes_observed_and_does_not_suppress_spa(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("deliberate nonconvergence")

    monkeypatch.setattr(cf, "evaluate_shared_normalized_fpa", fail)
    out = cf.compute_counterfactual_suite(make_fit(), pd.DataFrame({"winning_bid": [0.8]}), config())
    assert np.isnan(out["rev_fpa_structural"])
    assert out["rev_fpa_observed"] == 0.8
    assert out["rev_fpa_structural_status"] == "failed"
    assert not out["rev_fpa_structural_solver_converged"]
    assert "nonconvergence" in out["rev_fpa_structural_error"]
    assert out["rev_spa_hat_normalize_status"] == "ok"
    assert out["rev_spa_cf_add_t1_hat_pessimistic_status"] == "ok"


def test_failed_completion_containment_does_not_suppress_normalization():
    fit = make_fit()
    fit.reliable_value_bounds_by_type[1] = (1.0, 2.3)
    out = cf.compute_counterfactual_suite(fit, config=config(counterfactual_targets=["spa", "spa_add_type1"]))
    assert out["rev_spa_hat_normalize_status"] == "ok"
    assert out["rev_spa_cf_add_t1_hat_normalize_status"] == "ok"
    assert out["rev_spa_hat_pessimistic_status"] == "failed"
    assert "does not contain" in out["rev_spa_hat_pessimistic_error"]


def test_failed_density_does_not_suppress_absolute_cdf_completions():
    fit = make_fit()
    fit.f1_on_v_grid[:] = 0
    out = cf.compute_counterfactual_suite(fit, config=config(counterfactual_targets=["spa"]))
    assert out["rev_spa_hat_normalize_status"] == "failed"
    assert out["rev_spa_hat_pessimistic_status"] == "ok"
    assert out["rev_spa_hat_optimistic_status"] == "ok"


def test_invalid_bids_and_nonconvergence_rejected(monkeypatch):
    from heterogeneous_auctions.simulation import asymmetric_fpa_bidding as bidding

    fit = make_fit()
    p = cf.prepare_shared_normalized_primitives(fit.v_grid, fit.f1_on_v_grid, fit.f2_on_v_grid, config=config())
    def bad(v):
        return np.asarray(v) + 0.1
    monkeypatch.setattr(bidding, "solve_fpa_two_groups", lambda **kwargs: (bad, bad, {"converged": True}))
    with pytest.raises(RuntimeError, match="violates economic bounds or monotonicity"):
        cf.evaluate_shared_normalized_fpa(p, n1=3, n2=2)
    monkeypatch.setattr(bidding, "solve_fpa_two_groups", lambda **kwargs: (bad, bad, {"converged": False}))
    with pytest.raises(RuntimeError, match="did not converge"):
        cf.evaluate_shared_normalized_fpa(p, n1=3, n2=2)


def test_bad_fit_is_a_recorded_failure_not_a_batch_exception():
    out = cf.compute_counterfactual_suite(SimpleNamespace(), pd.DataFrame({"winning_bid": [0.8]}), config())
    assert out["rev_fpa_observed"] == 0.8
    assert out["rev_fpa_structural_status"] == "failed"
    assert out["rev_spa_cf_add_t2_hat_optimistic_status"] == "failed"


@pytest.mark.parametrize("invalid_kind", ["economic", "monotonicity", "nonfinite"])
def test_invalid_strategy_is_recorded_as_missing_fpa_without_suppressing_spa(monkeypatch, invalid_kind):
    from heterogeneous_auctions.simulation import asymmetric_fpa_bidding as bidding

    def invalid(v):
        v = np.asarray(v)
        if invalid_kind == "economic":
            return v + 0.1
        if invalid_kind == "monotonicity":
            return 0.04 - 0.01 * (v - v[0]) / (v[-1] - v[0])
        return np.full_like(v, np.nan)

    monkeypatch.setattr(bidding, "solve_fpa_two_groups", lambda **kwargs: (invalid, invalid, {"converged": True}))
    result = cf.compute_counterfactual_suite(
        make_fit(), config=config(counterfactual_targets=["baseline", "spa"]),
    )
    assert np.isnan(result["rev_fpa_structural"])
    assert result["rev_fpa_structural_status"] == "failed"
    assert invalid_kind in result["rev_fpa_structural_error"]
    assert result["rev_spa_hat_normalize_status"] == "ok"


def test_shared_common_support_is_selected_before_solving_and_records_all_mass():
    v = np.linspace(0.05, 2.5, 1001)
    f1 = ((v >= 0.5) & (v <= 2.0)).astype(float)
    f2 = ((v >= 0.3) & (v <= 2.2)).astype(float)
    p = cf.prepare_shared_normalized_primitives(v, f1, f2)
    assert np.all(p.f1_pdf > 0) and np.all(p.f2_pdf > 0)
    assert p.cdf1(p.v_grid[0]) == 0 and p.cdf1(p.v_grid[-1]) == 1
    assert p.cdf2(p.v_grid[0]) == 0 and p.cdf2(p.v_grid[-1]) == 1
    assert p.diagnostics["normalization_quantile_trim"] == 0.001
    assert p.diagnostics["smoothing_passes"] == 0
    # Intersecting the windows removes additional mass from the wider type.
    assert p.diagnostics["removed_mass_type2"] > 0.1
    assert p.diagnostics["removed_mass_type2"] > p.diagnostics["removed_mass_type1"]


def test_legacy_baseline_also_never_substitutes_observed_revenue(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("deliberate failure")

    monkeypatch.setattr(cf, "solve_asym_fpa_from_value_pdf", fail)
    result = cf.baseline_revenues(make_fit(), pd.DataFrame({"winning_bid": [0.8]}))
    assert np.isnan(result["rev_fpa_structural"])
    assert result["rev_fpa_observed"] == 0.8
    assert result["rev_fpa_structural_error"] == "deliberate failure"


def test_disabling_all_support_filters_preserves_zero_density_endpoints():
    v = np.linspace(0.05, 2.5, 1001)
    left_zero, right_zero = v - v[0], v[-1] - v
    p = cf.prepare_shared_normalized_primitives(v, left_zero, right_zero, config=config())
    np.testing.assert_array_equal(p.v_grid, v)
    assert p.f1_pdf[0] == 0 and p.f2_pdf[-1] == 0
    assert p.diagnostics["support_filter_disabled"]
    assert p.diagnostics["removed_mass_type1"] == pytest.approx(0, abs=1e-12)
    assert p.diagnostics["removed_mass_type2"] == pytest.approx(0, abs=1e-12)


def test_unfiltered_interior_zero_is_fpa_failure_without_preventing_spa():
    fit = make_fit()
    fit.f1_on_v_grid[(fit.v_grid > 1.1) & (fit.v_grid < 1.5)] = 0
    result = cf.compute_counterfactual_suite(fit, config=config(counterfactual_targets=["baseline", "spa"]))
    assert result["rev_fpa_structural_status"] == "failed"
    assert result["rev_fpa_structural_solver_attempted"] is False
    assert "positive densities" in result["rev_fpa_structural_error"]
    assert result["rev_spa_hat_normalize_status"] == "ok"


def test_small_endpoint_extrapolation_is_recorded_separately(monkeypatch):
    from heterogeneous_auctions.simulation import asymmetric_fpa_bidding as bidding

    fit = make_fit()
    p = cf.prepare_shared_normalized_primitives(fit.v_grid, fit.f1_on_v_grid, fit.f2_on_v_grid, config=config())

    def beta(v):
        v = np.asarray(v)
        return np.where(v == 0.05, 0.05 + 7e-6, 0.05 + 0.8 * (v - 0.05))

    monkeypatch.setattr(bidding, "solve_fpa_two_groups", lambda **kwargs: (beta, beta, {"converged": True}))
    with pytest.warns(RuntimeWarning, match="bids are unchanged"):
        _, diagnostics = cf.evaluate_shared_normalized_fpa(p, n1=3, n2=2)
    assert diagnostics["has_economic_violation"]
    assert not diagnostics["has_monotonicity_violation"]
    assert diagnostics["max_boundary_strategy_violation"] == pytest.approx(7e-6)
    assert diagnostics["max_interior_strategy_violation"] == 0
    assert diagnostics["strategy_tolerance"] == pytest.approx(1e-5 * 2.45)


@pytest.mark.parametrize('required_grid,expected_attempt', [(1000, 4), (2000, 5)])
def test_finer_fpa_retries_recover_same_primitives(monkeypatch, required_grid, expected_attempt):
    from heterogeneous_auctions.simulation import asymmetric_fpa_bidding as bidding
    fit = make_fit()
    p = cf.prepare_shared_normalized_primitives(fit.v_grid, fit.f1_on_v_grid, fit.f2_on_v_grid, config=config())
    calls = []
    def solver(**kwargs):
        calls.append(kwargs)
        assert kwargs['cdf1'] is p.cdf1 and kwargs['cdf2'] is p.cdf2
        np.testing.assert_array_equal(kwargs['pdf1'](p.v_grid), p.f1_pdf)
        np.testing.assert_array_equal(kwargs['pdf2'](p.v_grid), p.f2_pdf)
        assert (kwargs['vmin'], kwargs['vmax']) == (p.v_grid[0], p.v_grid[-1])
        assert kwargs['tol'] == 1e-9
        def beta(x):
            return .05 + .8 * (np.asarray(x) - .05)
        return beta, beta, {'converged': kwargs['n_grid'] >= required_grid}
    monkeypatch.setattr(bidding, 'solve_fpa_two_groups', solver)
    revenue, diag = cf.evaluate_shared_normalized_fpa(p, n1=3, n2=2)
    assert revenue == pytest.approx(.05 + 2.45 * 4/6, abs=2e-12)
    assert len(calls) == expected_attempt
    assert diag['n_grid'] == required_grid and diag['attempt'] == expected_attempt
    assert diag['primitives_fingerprint'] == p.diagnostics['fingerprint']
    assert not diag['first_attempt_succeeded']
    assert calls[-1]['relax'] == .6 and calls[-1]['reference_group'] == 2


@pytest.mark.parametrize('budget', [1, 3, 5])
def test_fpa_explicit_retry_budget_still_bounds_failed_solves(monkeypatch, budget):
    from heterogeneous_auctions.simulation import asymmetric_fpa_bidding as bidding
    fit = make_fit()
    p = cf.prepare_shared_normalized_primitives(fit.v_grid, fit.f1_on_v_grid, fit.f2_on_v_grid, config=config())
    calls = []
    def solver(**kwargs):
        calls.append(kwargs['n_grid'])
        def beta(x):
            return .05 + .8 * (np.asarray(x) - .05)
        return beta, beta, {'converged': False}
    monkeypatch.setattr(bidding, 'solve_fpa_two_groups', solver)
    with pytest.raises(cf.FPASolverError) as error:
        cf.evaluate_shared_normalized_fpa(p, n1=3, n2=2, config={'solver_max_attempts': budget})
    assert error.value.attempt_count == budget
    assert calls == [250, 400, 600, 1000, 2000][:budget]
