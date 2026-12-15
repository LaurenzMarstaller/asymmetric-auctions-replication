"""Regression coverage for audit B4's invalid-equilibrium acceptance gaps."""
import numpy as np
import pytest

from heterogeneous_auctions.simulation import dgp as module
from heterogeneous_auctions.simulation.asymmetric_fpa_bidding import solve_fpa_two_groups
from heterogeneous_auctions.simulation.dgp import GPV_DGP, Heterogeneous_GPV_DGP


@pytest.mark.parametrize("settings", [
    {"max_iter": 0}, {"max_iter": 1.5}, {"relax": 0}, {"relax": -0.1},
    {"relax": 1.01}, {"relax": np.nan}, {"tol": 0}, {"tol": np.inf},
    {"n_grid": 4}, {"n_grid": 80.5}, {"n1": 1.5}, {"n2": 0},
    {"reference_group": 3}, {"a": np.nan}, {"b": np.inf},
])
def test_dgp_rejects_invalid_numerical_settings(settings):
    with pytest.raises(ValueError):
        Heterogeneous_GPV_DGP(**settings)


def test_dgp_rejects_explicit_nonconvergence():
    with pytest.raises(RuntimeError, match="did not converge"):
        Heterogeneous_GPV_DGP(n_grid=1000, max_iter=1)


def test_tiny_relaxation_does_not_create_false_convergence():
    # An unchanged-looking relaxed update is not a solution of the equations.
    dist = GPV_DGP()
    other = GPV_DGP(mu=1)
    _, _, result = solve_fpa_two_groups(
        n1=3, n2=2, cdf1=dist.F, pdf1=dist.pdf, cdf2=other.F, pdf2=other.pdf,
        vmin=dist.a, vmax=dist.b, n_grid=80, max_iter=1, tol=1e-9,
        relax=1e-14, verbose=False,
    )
    assert result["history_max_delta_b"][-1] < 1e-9
    assert result["history_max_fixed_point_residual"][-1] > 1e-9
    assert not result["converged"]


@pytest.mark.parametrize("n1,n2", [(1, 1), (1, 2), (2, 1), (3, 2), (4, 2), (3, 3)])
@pytest.mark.parametrize("support", [(0.05, 2.5), (-3.0, -0.55)])
def test_valid_uniform_equilibrium_matches_formula_including_negative_support(n1, n2, support):
    a, b = support
    dgp = Heterogeneous_GPV_DGP(
        n1=n1, n2=n2, a=a, b=b, n_grid=250,
        dist_family1="uniform", dist_family2="uniform",
    )
    values = np.linspace(a, b, 1001)
    expected = a + (n1 + n2 - 1) / (n1 + n2) * (values - a)
    for beta in (dgp.bidOne, dgp.bidTwo):
        np.testing.assert_allclose(beta(values), expected, rtol=0, atol=2e-11)
    assert np.isfinite(dgp.sample(L=20).to_numpy()).all()


def test_default_grid_is_accepted_and_coarse_valid_grid_is_refined_without_changing_primitives():
    default = Heterogeneous_GPV_DGP(n_grid=1000)
    refined = Heterogeneous_GPV_DGP(n_grid=80)
    assert default.actual_solver_settings["n_grid"] == 1000
    assert not default._bid_out["refinements"]
    assert refined.solver_settings["n_grid"] == 80
    assert refined.actual_solver_settings["n_grid"] > 80
    assert refined._bid_out["refinements"]
    values = np.linspace(default.a, default.b, 1001)
    np.testing.assert_array_equal(default.dgp1.F(values), refined.dgp1.F(values))
    np.testing.assert_array_equal(default.dgp2.F(values), refined.dgp2.F(values))
    quality = refined._bid_out["equilibrium_validation"]
    assert quality["upper_endpoint_mismatch"] <= quality["strategy_tolerance"]
    assert quality["max_grid_profit_regret"] <= quality["profit_tolerance"]


@pytest.mark.parametrize("failure", ["nonfinite", "overbid", "decreasing", "endpoints", "profit"])
def test_false_converged_flag_does_not_bypass_economic_validation(monkeypatch, failure):
    calls = []

    def solver(**kwargs):
        calls.append(kwargs["n_grid"])
        a = kwargs["vmin"]
        def first(v):
            v = np.asarray(v)
            if failure == "nonfinite":
                return np.full_like(v, np.nan)
            if failure == "overbid":
                return v + 0.1
            if failure == "decreasing":
                return a - 0.1 * (v - a)
            return a + (0.2 if failure == "profit" else 0.8) * (v - a)
        def second(v):
            return first(v) - (0.1 if failure == "endpoints" else 0)
        return first, second, {"converged": True}

    monkeypatch.setattr(module, "solve_fpa_two_groups", solver)
    with pytest.raises(ValueError, match="failed validation"):
        Heterogeneous_GPV_DGP(n_grid=80, dist_family1="uniform", dist_family2="uniform")
    assert calls == [80, 160, 320, 640, 1280]


def test_nonfinite_sample_is_rejected_even_after_constructor_validation(monkeypatch):
    dgp = Heterogeneous_GPV_DGP(n_grid=1000)
    monkeypatch.setattr(dgp, "_bid1", lambda v: np.full_like(v, np.nan))
    with pytest.raises(ValueError, match="nonfinite"):
        dgp.sample(L=20, winner_only=True)
    homogeneous = GPV_DGP()
    monkeypatch.setattr(homogeneous, "bidding_function", lambda v, I: np.full_like(v, np.nan))
    with pytest.raises(ValueError, match="nonfinite"):
        homogeneous.sample(L=20, winner_only=True)


def test_unstable_uniform_9_1_solve_cannot_produce_nonfinite_observations():
    try:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            dgp = Heterogeneous_GPV_DGP(n1=9, n2=1, n_grid=250,
                                      dist_family1="uniform", dist_family2="uniform")
    except (ValueError, RuntimeError):
        return
    assert np.isfinite(dgp.sample(L=20).to_numpy()).all()
