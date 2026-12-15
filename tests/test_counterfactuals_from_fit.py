from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from heterogeneous_auctions.simulation.counterfactuals_from_fit import (
    CompletedPrimitiveCDF,
    CompletedValueDistribution,
    _build_completed_primitive_cdf,
    _prepare_completed_value_distribution,
    _prepare_density_with_mass_completion,
    adapt_fit_result,
    baseline_revenues,
    cdf_from_pdf_grid,
    counterfactual_add_type1,
    counterfactual_add_type2,
    counterfactual_spa,
    expected_fpa_revenue_two_types_from_value_pdfs_and_strategies,
    expected_fpa_revenue_two_types_from_bid_cdfs,
    expected_spa_revenue_two_types_from_cdfs,
    expected_spa_revenue_two_types_from_completed_cdfs,
    expected_spa_revenue_two_types_from_completed_distributions,
    normalize_pdf_on_grid,
)
from heterogeneous_auctions.simulation.dgp import Heterogeneous_GPV_DGP
from heterogeneous_auctions.simulation.estimators import GPV_Estimator_Two_Types


def _make_fit_result() -> SimpleNamespace:
    v = np.linspace(0.055, 2.5, 220)
    f1 = np.exp(-0.5 * ((v - 0.9) / 0.35) ** 2)
    f2 = np.exp(-0.5 * ((v - 1.2) / 0.45) ** 2)
    return SimpleNamespace(
        v_grid=v,
        f1_on_v_grid=f1,
        f2_on_v_grid=f2,
        n1=2,
        n2=1,
        winner_only=True,
        trim_pseudo_bounds_by_type={
            1: (0.35, 2.05),
            2: (0.45, 2.15),
        },
        trim_pseudo_bounds_padded_by_type=None,
        counterfactual_tail_masses_by_type={
            1: {"lower_mass": 0.08, "upper_mass": 0.12},
            2: {"lower_mass": 0.05, "upper_mass": 0.10},
        },
    )


def _make_uniform_fit_result() -> SimpleNamespace:
    """A valid symmetric success case; arbitrary fitted tails may fail solving."""
    fit = _make_fit_result()
    fit.v_grid = np.linspace(0.05, 2.5, 1001)
    fit.f1_on_v_grid = np.ones_like(fit.v_grid) / 2.45
    fit.f2_on_v_grid = fit.f1_on_v_grid.copy()
    fit.trim_pseudo_bounds_by_type = {1: (0.05, 2.5), 2: (0.05, 2.5)}
    fit.counterfactual_tail_masses_by_type = {
        t: {"lower_mass": 0.0, "upper_mass": 0.0} for t in (1, 2)
    }
    return fit


def test_pdf_normalization_and_cdf() -> None:
    fit = _make_fit_result()
    v = fit.v_grid
    f_norm = normalize_pdf_on_grid(v, fit.f1_on_v_grid)
    area = float(np.trapezoid(f_norm, v))
    assert np.isclose(area, 1.0, atol=1e-8)

    F_grid, F = cdf_from_pdf_grid(v, f_norm)
    assert np.isclose(F_grid[-1], 1.0, atol=1e-8)
    assert np.all(np.diff(F_grid) >= -1e-12)
    assert np.isclose(float(F(v[0])), 0.0, atol=1e-8)
    assert np.isclose(float(F(v[-1])), 1.0, atol=1e-8)


def test_cdf_from_pdf_grid_warns_and_recovers_if_pdf_not_normalized() -> None:
    v = np.linspace(0.0, 1.0, 300)
    f_not_normalized = 2.0 * np.ones_like(v)
    with pytest.warns(RuntimeWarning, match="CDF mass check failed"):
        F_grid, F = cdf_from_pdf_grid(v, f_not_normalized)
    assert np.isclose(F_grid[0], 0.0, atol=1e-12)
    assert np.isclose(F_grid[-1], 1.0, atol=1e-12)
    assert np.all(np.diff(F_grid) >= -1e-12)
    assert np.isclose(float(F(v[-1])), 1.0, atol=1e-12)


def test_expected_revenue_formulas_uniform_benchmark() -> None:
    grid = np.linspace(0.0, 1.0, 4001)

    def _uniform_cdf(x):
        return np.clip(np.asarray(x, dtype=float), 0.0, 1.0)

    spa = expected_spa_revenue_two_types_from_cdfs(grid, _uniform_cdf, _uniform_cdf, n1=1, n2=1)
    fpa = expected_fpa_revenue_two_types_from_bid_cdfs(grid, _uniform_cdf, _uniform_cdf, n1=1, n2=1)
    fpa_from_value = expected_fpa_revenue_two_types_from_value_pdfs_and_strategies(
        v_grid=grid,
        f1_norm=np.ones_like(grid),
        f2_norm=np.ones_like(grid),
        beta1=lambda x: np.asarray(x, dtype=float),
        beta2=lambda x: np.asarray(x, dtype=float),
        n1=1,
        n2=1,
    )
    assert np.isclose(spa, 1.0 / 3.0, atol=2e-3)
    assert np.isclose(fpa, 2.0 / 3.0, atol=2e-3)
    assert np.isclose(fpa_from_value, 2.0 / 3.0, atol=2e-3)


def test_expected_revenue_formulas_shifted_support_include_lower_bound() -> None:
    a, b = 2.0, 3.0
    grid = np.linspace(a, b, 4001)

    def _shifted_uniform_cdf(x):
        x_arr = np.asarray(x, dtype=float)
        return np.clip((x_arr - a) / (b - a), 0.0, 1.0)

    spa = expected_spa_revenue_two_types_from_cdfs(grid, _shifted_uniform_cdf, _shifted_uniform_cdf, n1=1, n2=1)
    fpa = expected_fpa_revenue_two_types_from_bid_cdfs(grid, _shifted_uniform_cdf, _shifted_uniform_cdf, n1=1, n2=1)
    assert np.isclose(spa, a + (b - a) / 3.0, atol=2e-3)
    assert np.isclose(fpa, a + 2.0 * (b - a) / 3.0, atol=2e-3)


def test_pessimistic_completion_uses_recorded_lower_and_upper_tail_mass() -> None:
    v = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5], dtype=float)
    f_raw = np.array([0.0, 0.0, 0.35, 0.30, 0.20, 0.0], dtype=float)
    tail_metadata = {
        "lower_mass": 0.15,
        "upper_mass": 0.25,
        "trim_low": 1.0,
        "trim_high": 2.0,
        "support_lower_bound": 0.055,
        "support_upper_bound": 2.5,
        "source": "unit_test",
    }

    v_out, f_out, info = _prepare_density_with_mass_completion(
        v_grid=v,
        f_hat_raw=f_raw,
        mass_completion="pessimistic",
        trim_q=0.0,
        trim_mode="none",
        tail_metadata=tail_metadata,
    )

    lower_left, lower_right = info["lower_completion_interval"]
    upper_left, upper_right = info["upper_completion_interval"]
    assert np.isclose(float(np.trapezoid(f_out, v_out)), 1.0, atol=1e-10)
    assert np.isclose(float(info["lower_truncated_mass_target"]), 0.15, atol=1e-12)
    assert np.isclose(float(info["upper_truncated_mass_target"]), 0.25, atol=1e-12)
    assert np.isclose(float(lower_left), 0.055, atol=1e-12)
    assert float(lower_right) <= 1.0 + 1e-12
    assert float(upper_left) >= 2.0 - 1e-12
    assert float(upper_right) <= 2.5 + 1e-12
    lower_mask = (v_out >= float(lower_left)) & (v_out <= float(lower_right))
    upper_mask = (v_out >= float(upper_left)) & (v_out <= float(upper_right))
    assert float(np.trapezoid(f_out[lower_mask], v_out[lower_mask])) > 0.0
    assert float(np.trapezoid(f_out[upper_mask], v_out[upper_mask])) > 0.0


def test_optimistic_completion_places_mass_at_trim_low_and_support_upper() -> None:
    v = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5], dtype=float)
    f_raw = np.array([0.0, 0.0, 0.35, 0.30, 0.20, 0.0], dtype=float)
    tail_metadata = {
        "lower_mass": 0.15,
        "upper_mass": 0.25,
        "trim_low": 1.0,
        "trim_high": 2.0,
        "support_lower_bound": 0.055,
        "support_upper_bound": 2.5,
        "source": "unit_test",
    }

    _, f_norm, _ = _prepare_density_with_mass_completion(
        v_grid=v,
        f_hat_raw=f_raw,
        mass_completion="normalize",
        trim_q=0.0,
        trim_mode="none",
    )
    v_out, f_opt, info = _prepare_density_with_mass_completion(
        v_grid=v,
        f_hat_raw=f_raw,
        mass_completion="optimistic",
        trim_q=0.0,
        trim_mode="none",
        tail_metadata=tail_metadata,
    )

    lower_left, lower_right = info["lower_completion_interval"]
    upper_left, upper_right = info["upper_completion_interval"]
    assert np.isclose(float(np.trapezoid(f_opt, v_out)), 1.0, atol=1e-10)
    assert float(lower_right) <= 1.0 + 1e-12
    assert float(lower_left) >= 0.055 - 1e-12
    assert float(upper_left) >= 2.0 - 1e-12
    assert np.isclose(float(upper_right), 2.5, atol=1e-12)
    assert not np.allclose(
        np.interp(v, v_out, f_opt, left=0.0, right=0.0),
        f_norm,
    )


def test_extremal_completion_keeps_exact_tail_atoms_and_mass() -> None:
    v = np.linspace(0.055, 2.5, 501)
    f_raw = np.exp(-0.5 * ((v - 1.3) / 0.35) ** 2)
    metadata = {
        "lower_mass": 0.15,
        "upper_mass": 0.25,
        "trim_low": 0.6,
        "trim_high": 2.0,
        "support_lower_bound": 0.055,
        "support_upper_bound": 2.5,
        "source": "unit_test",
    }

    pessimistic = _prepare_completed_value_distribution(
        v,
        f_raw,
        mass_completion="pessimistic",
        trim_q=0.0,
        trim_mode="none",
        tail_metadata=metadata,
    )
    optimistic = _prepare_completed_value_distribution(
        v,
        f_raw,
        mass_completion="optimistic",
        trim_q=0.0,
        trim_mode="none",
        tail_metadata=metadata,
    )

    for completed in (pessimistic, optimistic):
        assert np.isclose(completed.lower_atom_mass, 0.15, atol=1e-12)
        assert np.isclose(completed.upper_atom_mass, 0.25, atol=1e-12)
        assert np.isclose(completed.interior_mass, 0.60, atol=1e-12)
        assert np.isclose(completed.total_mass, 1.0, atol=1e-12)

    assert np.isclose(pessimistic.lower_atom_location, 0.055, atol=1e-12)
    assert np.isclose(pessimistic.upper_atom_location, 2.0, atol=1e-12)
    assert np.isclose(optimistic.lower_atom_location, 0.6, atol=1e-12)
    assert np.isclose(optimistic.upper_atom_location, 2.5, atol=1e-12)

    comparison_grid = np.linspace(0.055, 2.5, 1001)
    assert np.all(
        optimistic.cdf(comparison_grid) <= pessimistic.cdf(comparison_grid) + 1e-12
    )


def test_adapter_prefers_padded_interior_bounds_and_true_support() -> None:
    fit = _make_fit_result()
    fit.trim_pseudo_bounds_padded_by_type = {
        1: (0.40, 2.00),
        2: (0.50, 2.10),
    }
    adapter = adapt_fit_result(fit)

    assert np.isclose(adapter.tail_metadata_type1.trim_low, 0.40, atol=1e-12)
    assert np.isclose(adapter.tail_metadata_type1.trim_high, 2.00, atol=1e-12)
    assert np.isclose(adapter.tail_metadata_type2.trim_low, 0.50, atol=1e-12)
    assert np.isclose(adapter.tail_metadata_type2.trim_high, 2.10, atol=1e-12)
    assert np.isclose(adapter.tail_metadata_type1.support_lower_bound, 0.05, atol=1e-12)
    assert np.isclose(adapter.tail_metadata_type1.support_upper_bound, 2.5, atol=1e-12)


def test_spa_revenue_integrates_point_mass_jumps_exactly() -> None:
    support_lower, support_upper = 0.055, 2.5
    grid = np.array([support_lower, support_upper], dtype=float)
    distribution = CompletedValueDistribution(
        v_grid=grid,
        interior_pdf=np.zeros_like(grid),
        lower_atom_location=support_lower,
        lower_atom_mass=0.5,
        upper_atom_location=support_upper,
        upper_atom_mass=0.5,
        support_lower_bound=support_lower,
        support_upper_bound=support_upper,
    )

    revenue = expected_spa_revenue_two_types_from_completed_distributions(
        distribution,
        distribution,
        n1=1,
        n2=1,
    )
    expected = support_lower + 0.25 * (support_upper - support_lower)
    assert np.isclose(revenue, expected, atol=1e-12)


def test_prepare_density_with_mass_completion_zero_mass_returns_zero_density() -> None:
    v = np.linspace(0.055, 2.5, 11)
    f_raw = np.zeros_like(v)

    v_out, f_out, info = _prepare_density_with_mass_completion(
        v_grid=v,
        f_hat_raw=f_raw,
        mass_completion="normalize",
        trim_q=0.0,
        trim_mode="none",
    )

    assert np.isclose(v_out[0], 0.05, atol=1e-12)
    assert np.all(np.isin(v, v_out))
    assert np.allclose(f_out, 0.0)
    assert bool(info.get("zero_mass_input", False)) is True
    assert np.isclose(float(info["support_mass_pre_completion"]), 0.0, atol=1e-12)


def test_prepare_density_with_mass_completion_raises_on_negative_density() -> None:
    v = np.linspace(0.0, 1.0, 11)
    f_raw = np.ones_like(v)
    f_raw[4] = -1e-2

    with pytest.raises(ValueError, match="negative values"):
        _prepare_density_with_mass_completion(
            v_grid=v,
            f_hat_raw=f_raw,
            mass_completion="normalize",
            trim_q=0.0,
            trim_mode="none",
        )


def test_counterfactual_estimators_raise_when_normalize_mass_is_zero() -> None:
    fit = _make_fit_result()
    fit.f1_on_v_grid = np.zeros_like(fit.v_grid)
    fit.f2_on_v_grid = np.zeros_like(fit.v_grid)
    cfg = {"mass_completion_modes": ["normalize"]}

    with pytest.raises(ValueError, match="zero usable mass"):
        counterfactual_spa(fit, config=cfg)
    with pytest.raises(ValueError, match="zero usable mass"):
        counterfactual_add_type1(fit, config=cfg)
    with pytest.raises(ValueError, match="zero usable mass"):
        counterfactual_add_type2(fit, config=cfg)


def test_adapt_guard_rejects_non_winner_setting() -> None:
    fit = _make_fit_result()
    fit.winner_only = False
    with pytest.raises(NotImplementedError):
        adapt_fit_result(fit)


def test_counterfactual_rejects_removed_mass_completion_alias() -> None:
    with pytest.raises(ValueError, match="Unknown mass completion mode"):
        counterfactual_spa(
            _make_fit_result(),
            config={"mass_completion_modes": ["atom_zero"]},
        )


def test_counterfactual_postfit_apis_smoke() -> None:
    fit = _make_uniform_fit_result()
    data = pd.DataFrame(
        {
            "winning_bid": np.array([0.35, 0.44, 0.51, 0.41, 0.47], dtype=float),
            "winner_group": np.array([1, 2, 1, 1, 2], dtype=int),
        }
    )
    cfg = {
        "n_mc_auctions": 300,
        "random_seed": 17,
        "solver_n_grid": 220,
        "solver_max_iter": 80,
        "solver_tol": 1e-9,
        "solver_relax": 0.8,
    }

    base = baseline_revenues(fit, data=data)
    assert "rev_fpa_structural" in base
    assert "rev_fpa_observed" in base
    assert np.isfinite(base["rev_fpa_structural"])
    assert np.isfinite(base["rev_fpa_observed"])

    spa = counterfactual_spa(fit, data=data, config=cfg)
    add_t1 = counterfactual_add_type1(fit, data=data, config=cfg)
    add_t2 = counterfactual_add_type2(fit, data=data, config=cfg)

    assert "rev_spa_hat" in spa
    assert "rev_fpa_cf_add_t1_hat" in add_t1
    assert "rev_fpa_cf_add_t2_hat" in add_t2
    assert np.isfinite(spa["rev_spa_hat"])
    assert np.isfinite(add_t1["rev_fpa_cf_add_t1_hat"])
    assert np.isfinite(add_t2["rev_fpa_cf_add_t2_hat"])

    for mode in ("normalize", "pessimistic", "optimistic"):
        spa_key = f"rev_spa_hat_{mode}"
        t1_key = f"rev_fpa_cf_add_t1_hat_{mode}"
        t2_key = f"rev_fpa_cf_add_t2_hat_{mode}"
        assert spa_key in spa
        assert t1_key in add_t1
        assert t2_key in add_t2
        assert np.isfinite(spa[spa_key])
        assert np.isfinite(add_t1[t1_key])
        assert np.isfinite(add_t2[t2_key])

    assert np.isclose(spa["rev_spa_hat"], spa["rev_spa_hat_normalize"], atol=1e-12)
    assert np.isclose(add_t1["rev_fpa_cf_add_t1_hat"], add_t1["rev_fpa_cf_add_t1_hat_normalize"], atol=1e-12)
    assert np.isclose(add_t2["rev_fpa_cf_add_t2_hat"], add_t2["rev_fpa_cf_add_t2_hat_normalize"], atol=1e-12)


def test_small_sample_counterfactuals_use_recorded_tail_masses() -> None:
    dgp = Heterogeneous_GPV_DGP(
        mu1=0.0,
        sigma1=1.0,
        mu2=1.0,
        sigma2=1.0,
        a=0.055,
        b=2.5,
        n1=3,
        n2=2,
        n_grid=160,
    )
    fit_kwargs = {
        "n1": 3,
        "n2": 2,
        "b_grid_min": 0.0,
        "b_grid_max": 3.0,
        "v_grid_min": 0.0,
        "v_grid_max": 2.6,
        "grid_size": 160,
        "winner_only": True,
    }
    cfg = {
        "mass_completion_modes": ["normalize", "pessimistic", "optimistic"],
        "solver_n_grid": 120,
        "solver_max_iter": 80,
        "solver_tol": 1e-8,
        "solver_relax": 0.8,
        "stable_solver_profile": True,
        "allow_unstable_raw_fallback": False,
        "trim_mass_epsilon": 1e-5,
        "support_upper_bound": 2.5,
    }

    for seed in (1, 2):
        data = dgp.sample(L=120, I=5, seed=seed, winner_only=True)
        estimator = GPV_Estimator_Two_Types(kernel="triweight")
        estimator.fit(data, 5, **fit_kwargs)
        adapter = adapt_fit_result(estimator, data=data, config=cfg)
        for tail_info in (adapter.tail_metadata_type1, adapter.tail_metadata_type2):
            assert np.isfinite(float(tail_info.lower_mass))
            assert np.isfinite(float(tail_info.upper_mass))
            assert 0.0 <= float(tail_info.lower_mass) <= 1.0
            assert 0.0 <= float(tail_info.upper_mass) <= 1.0
            assert float(tail_info.lower_mass + tail_info.upper_mass) <= 1.0 + 1e-12
            assert np.isfinite(float(tail_info.trim_low))
            assert np.isfinite(float(tail_info.trim_high))
            assert str(tail_info.source) == "estimator_recorded"

        assert estimator.primitive_cdf_by_type is not None


class _StepPrimitiveCDF:
    def __init__(self, nodes, masses, *, reliable_bounds=(0.5, 2.3)):
        self.value_nodes = np.asarray(nodes, dtype=float)
        self._masses = np.asarray(masses, dtype=float)
        self.reliable_bounds = reliable_bounds

    def cdf(self, x):
        x_arr = np.asarray(x, dtype=float)
        flat = x_arr.reshape(-1)
        cumulative = np.concatenate(([0.0], np.cumsum(self._masses)))
        indices = np.searchsorted(self.value_nodes, flat, side="right")
        result = cumulative[indices].reshape(x_arr.shape)
        return float(result) if result.ndim == 0 else result


def _make_direct_cdf_fit() -> SimpleNamespace:
    fit = _make_fit_result()
    type1 = _StepPrimitiveCDF(
        nodes=[0.4, 1.0, 1.5, 2.0, 2.4],
        masses=[0.10, 0.20, 0.30, 0.25, 0.15],
    )
    type2 = _StepPrimitiveCDF(
        nodes=[0.5, 1.1, 1.6, 2.05, 2.45],
        masses=[0.08, 0.17, 0.30, 0.25, 0.20],
    )
    fit.primitive_cdf_by_type = {1: type1, 2: type2}
    fit.reliable_value_bounds_by_type = {
        1: type1.reliable_bounds,
        2: type2.reliable_bounds,
    }
    return fit


def test_fixed_cutoffs_use_direct_cdf_and_order_spa_completions() -> None:
    fit = _make_direct_cdf_fit()
    cfg = {
        "mass_completion_modes": ["pessimistic", "optimistic"],
        "value_support": [0.05, 2.5],
        "interior_inference_region": [0.9, 2.1],
    }

    adapter = adapt_fit_result(fit, config=cfg)
    assert adapter.tail_metadata_type1.source == "product_limit_cdf_fixed_inference_region"
    assert np.isclose(adapter.tail_metadata_type1.lower_mass, 0.10)
    assert np.isclose(adapter.tail_metadata_type1.upper_mass, 0.15)
    assert np.isclose(adapter.tail_metadata_type2.lower_mass, 0.08)
    assert np.isclose(adapter.tail_metadata_type2.upper_mass, 0.20)

    result = counterfactual_spa(fit, config=cfg)
    pessimistic = float(result["rev_spa_hat_pessimistic"])
    optimistic = float(result["rev_spa_hat_optimistic"])
    assert pessimistic < optimistic
    for mode in ("pessimistic", "optimistic"):
        diagnostics = result["counterfactual_spa_results_by_mass"][mode]["diagnostics"]
        assert diagnostics["mass_handling"]["convention"] == (
            "direct_absolute_product_limit_cdf"
        )
        assert diagnostics["completion_ordering"]["pessimistic_le_optimistic"] is True


def test_direct_tail_metadata_excludes_both_retained_endpoint_atoms() -> None:
    adapter = adapt_fit_result(
        _make_direct_cdf_fit(),
        config={"value_support": [0.05, 2.5], "interior_inference_region": [1.0, 2.0]},
    )
    # Type 1 has .2 mass at ell=1 and .25 at u=2. Both remain retained.
    assert adapter.tail_metadata_type1.lower_mass == pytest.approx(.1)
    assert adapter.tail_metadata_type1.upper_mass == pytest.approx(.15)


def test_completed_direct_cdf_keeps_interior_and_integrates_atoms_exactly() -> None:
    primitive = _StepPrimitiveCDF(
        nodes=[0.4, 1.0, 1.5, 2.0, 2.4],
        masses=[0.10, 0.20, 0.30, 0.25, 0.15],
    )
    pessimistic = _build_completed_primitive_cdf(
        primitive,
        completion_mode="pessimistic",
        support_lower_bound=0.05,
        support_upper_bound=2.5,
        interior_lower=0.9,
        interior_upper=2.1,
    )
    optimistic = _build_completed_primitive_cdf(
        primitive,
        completion_mode="optimistic",
        support_lower_bound=0.05,
        support_upper_bound=2.5,
        interior_lower=0.9,
        interior_upper=2.1,
    )
    interior_probe = np.array([0.9, 1.2, 1.7])
    assert np.allclose(pessimistic.cdf(interior_probe), primitive.cdf(interior_probe))
    assert np.allclose(optimistic.cdf(interior_probe), primitive.cdf(interior_probe))
    # The original u atom stays at u, and the pessimistic strict upper tail
    # is added there as a literal, right-continuous atom.
    assert pessimistic.cdf(2.1) == 1.0
    assert optimistic.cdf(2.1) == primitive.cdf(2.1)
    assert np.all(
        optimistic.cdf(np.linspace(0.05, 2.5, 101))
        <= pessimistic.cdf(np.linspace(0.05, 2.5, 101)) + 1e-12
    )
    pess_revenue = expected_spa_revenue_two_types_from_completed_cdfs(
        pessimistic, pessimistic, n1=1, n2=1
    )
    opt_revenue = expected_spa_revenue_two_types_from_completed_cdfs(
        optimistic, optimistic, n1=1, n2=1
    )
    assert pess_revenue < opt_revenue


def test_fixed_inference_region_must_be_supported_by_reliability_region() -> None:
    fit = _make_direct_cdf_fit()
    fit.reliable_value_bounds_by_type[2] = (1.0, 2.3)
    with pytest.raises(ValueError, match="does not contain"):
        adapt_fit_result(
            fit,
            config={
                "value_support": [0.05, 2.5],
                "interior_inference_region": [0.9, 2.1],
            },
        )


def test_counterfactual_fpa_is_deterministic_given_fit() -> None:
    fit = _make_uniform_fit_result()
    data = pd.DataFrame(
        {
            "winning_bid": np.array([0.35, 0.44, 0.51, 0.41, 0.47], dtype=float),
            "winner_group": np.array([1, 2, 1, 1, 2], dtype=int),
        }
    )
    cfg_a = {
        "n_mc_auctions": 200,
        "random_seed": 5,
        "solver_n_grid": 220,
        "solver_max_iter": 80,
        "solver_tol": 1e-9,
        "solver_relax": 0.8,
    }
    cfg_b = dict(cfg_a)
    cfg_b["n_mc_auctions"] = 5000
    cfg_b["random_seed"] = 123456

    add_t1_a = counterfactual_add_type1(fit, data=data, config=cfg_a)
    add_t1_b = counterfactual_add_type1(fit, data=data, config=cfg_b)
    add_t2_a = counterfactual_add_type2(fit, data=data, config=cfg_a)
    add_t2_b = counterfactual_add_type2(fit, data=data, config=cfg_b)

    assert np.isclose(add_t1_a["rev_fpa_cf_add_t1_hat"], add_t1_b["rev_fpa_cf_add_t1_hat"], atol=1e-12)
    assert np.isclose(add_t2_a["rev_fpa_cf_add_t2_hat"], add_t2_b["rev_fpa_cf_add_t2_hat"], atol=1e-12)


def test_counterfactual_solver_stability_kwargs_are_forwarded(monkeypatch) -> None:
    import heterogeneous_auctions.simulation.counterfactuals_from_fit as cf_mod

    fit = _make_fit_result()
    captured: dict[str, object] = {}

    def _fake_solver(v_grid, f1_pdf, f2_pdf, n1, n2, **kwargs):
        del v_grid, f1_pdf, f2_pdf, n1, n2
        captured.update(kwargs)
        return (
            lambda x: np.asarray(x, dtype=float),
            lambda x: np.asarray(x, dtype=float),
            {"first_attempt_succeeded": True},
        )

    monkeypatch.setattr(cf_mod, "solve_asym_fpa_from_value_pdf", _fake_solver)

    out = counterfactual_add_type1(
        fit,
        config={
            "stable_solver_profile": False,
            "allow_unstable_raw_fallback": True,
            "solver_max_attempts": 7,
        },
    )

    assert np.isfinite(out["rev_fpa_cf_add_t1_hat"])
    assert captured["stable_solver_profile"] is False
    assert captured["allow_unstable_raw_fallback"] is True
    assert captured["solver_max_attempts"] == 7
    assert captured["return_diagnostics"] is True
    assert out["counterfactual_add_type1_normalize_first_attempt_succeeded"] is True
