from __future__ import annotations

import numpy as np
import pytest

from heterogeneous_auctions.simulation import asymmetric_fpa_bidding as bidding
from heterogeneous_auctions.simulation import counterfactuals_from_fit as cf


def _primitives():
    v = np.linspace(0.05, 2.5, 301)
    f1 = np.ones_like(v)
    f2 = 2.0 * np.ones_like(v)
    return v, f1, f2


@pytest.mark.parametrize("stable_profile", [True, False])
def test_solver_tries_supplied_normalized_pdfs_and_support_first(monkeypatch, stable_profile):
    v, f1, f2 = _primitives()
    expected = [cf.normalize_pdf_on_grid(v, f) for f in (f1, f2)]
    calls = []

    def solver(**kwargs):
        calls.append(kwargs)
        assert (kwargs["vmin"], kwargs["vmax"]) == (v[0], v[-1])
        for i, pdf in enumerate(expected, start=1):
            np.testing.assert_allclose(kwargs[f"pdf{i}"](v), pdf)
            levels, _ = cf.cdf_from_pdf_grid(v, pdf)
            np.testing.assert_allclose(kwargs[f"cdf{i}"](v), levels)
        def beta(x):
            return 0.05 + 0.8 * (np.asarray(x) - 0.05)
        return beta, beta, {"converged": True}

    monkeypatch.setattr(bidding, "solve_fpa_two_groups", solver)
    _, _, diag = cf.solve_asym_fpa_from_value_pdf(
        v, f1, f2, n1=3, n2=2, stable_solver_profile=stable_profile,
        allow_unstable_raw_fallback=False, return_diagnostics=True,
    )
    assert len(calls) == 1
    assert diag["first_attempt_succeeded"]
    assert diag["primitive_attempt"] == "raw"


@pytest.mark.parametrize("stable_profile,raw_attempts", [(True, 5), (False, 6)])
def test_solver_never_changes_primitives_after_failures(monkeypatch, stable_profile, raw_attempts):
    v, f1, f2 = _primitives()
    # A nonconstant shape detects smoothing and truncation, not just rescaling.
    f1 = f1 + np.exp(-((v - 0.7) / 0.08) ** 2)
    expected = [cf.normalize_pdf_on_grid(v, f) for f in (f1, f2)]
    calls = []

    def solver(**kwargs):
        calls.append(kwargs)
        assert (kwargs["vmin"], kwargs["vmax"]) == (v[0], v[-1])
        for i, pdf in enumerate(expected, start=1):
            np.testing.assert_allclose(kwargs[f"pdf{i}"](v), pdf)
        raise RuntimeError("Original primitives could not be solved.")

    monkeypatch.setattr(bidding, "solve_fpa_two_groups", solver)
    with pytest.raises(RuntimeError, match="failed for all"):
        cf.solve_asym_fpa_from_value_pdf(v, f1, f2, n1=3, n2=2,
                                       stable_solver_profile=stable_profile)
    assert len(calls) == raw_attempts


def test_solver_does_not_skip_raw_attempts_to_fit_fallbacks_in_budget(monkeypatch):
    v, f1, f2 = _primitives()
    expected = cf.normalize_pdf_on_grid(v, f1)
    calls = []

    def solver(**kwargs):
        calls.append(kwargs)
        np.testing.assert_allclose(kwargs["pdf1"](v), expected)
        raise RuntimeError("Original primitives could not be solved.")

    monkeypatch.setattr(bidding, "solve_fpa_two_groups", solver)
    with pytest.raises(RuntimeError, match="solver_max_attempts_reached=2"):
        cf.solve_asym_fpa_from_value_pdf(v, f1, f2, n1=3, n2=2, solver_max_attempts=2)
    assert len(calls) == 2


def test_finite_invalid_bid_between_old_probe_points_triggers_retry(monkeypatch):
    v, f1, f2 = _primitives()
    calls = []

    def solver(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            def beta(x):
                return np.where(np.asarray(x) == v[100], v[100] + 0.1, 0.05 + 0.8 * (np.asarray(x) - 0.05))
        else:
            def beta(x):
                return 0.05 + 0.8 * (np.asarray(x) - 0.05)
        return beta, beta, {"converged": True}

    monkeypatch.setattr(bidding, "solve_fpa_two_groups", solver)
    _, _, diag = cf.solve_asym_fpa_from_value_pdf(v, f1, f2, n1=3, n2=2, return_diagnostics=True)
    assert len(calls) == 2
    assert diag["primitive_attempt"] == "raw"
    assert not diag["type1_strategy"]["has_economic_violation"]
    assert not diag["type2_strategy"]["has_monotonicity_violation"]


@pytest.mark.parametrize('required_grid,expected_attempt', [(1000, 4), (2000, 5)])
def test_legacy_fine_retries_preserve_supplied_density(monkeypatch, required_grid, expected_attempt):
    v, f1, f2 = _primitives()
    expected = [cf.normalize_pdf_on_grid(v, f) for f in (f1,f2)]
    calls = []
    def solver(**kwargs):
        calls.append(kwargs)
        for i,pdf in enumerate(expected, start=1):
            np.testing.assert_array_equal(kwargs[f'pdf{i}'](v), pdf)
        def beta(x):
            return .05 + .8 * (np.asarray(x)-.05)
        return beta,beta,{'converged':kwargs['n_grid'] >= required_grid}
    monkeypatch.setattr(bidding, 'solve_fpa_two_groups', solver)
    _,_,diag = cf.solve_asym_fpa_from_value_pdf(v,f1,f2,3,2,solver_n_grid=250,return_diagnostics=True)
    assert len(calls) == expected_attempt
    assert diag['n_grid'] == required_grid and diag['primitive_attempt'] == 'raw'
    assert diag['relax'] == .6
    assert calls[-1]['tol'] == 1e-12
