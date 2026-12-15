"""Check the empirical closed-completion adapter independently of its integrator."""

from dataclasses import replace
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from heterogeneous_auctions.simulation.counterfactuals_from_fit import (
    complete_primitive_cdf,
    expected_spa_revenue_two_types_from_completed_cdfs,
)
from heterogeneous_auctions.simulation.estimators import AbsoluteProductLimitCDF, PrimitiveValueCDF


def primitive(nodes, maximum_masses, n=1):
    maximum = AbsoluteProductLimitCDF(np.asarray(nodes), np.asarray(maximum_masses), 0.0, (-1.0, 1.0))
    return PrimitiveValueCDF(maximum, n)


def complete(raw, mode, support, attachments):
    return complete_primitive_cdf(
        raw, completion_mode=mode, support_lower_bound=support[0], support_upper_bound=support[1],
        interior_lower=attachments[0], interior_upper=attachments[1],
    )


@pytest.mark.parametrize("mode", ["normalize", "pessimistic", "optimistic"])
@pytest.mark.parametrize("tail,large,original_count,expected", [
    (1e-9, 1e18, 1, 1.0),
    (1e-20, 1e40, 3, 1.0 / 9.0),
])
def test_completed_revenue_preserves_rare_upper_atoms(mode, tail, large, original_count, expected):
    raw = primitive([0.0, large], [1.0 - tail, tail], n=original_count)
    distribution = complete(raw, mode, (-1.0, 2 * large), (-0.5, 1.5 * large))
    # With two bidders, the second highest is large only when both draw it.
    # The 1e-20 maximum jump disappears in rounded CDF-level differences.
    revenue = expected_spa_revenue_two_types_from_completed_cdfs(distribution, distribution, 1, 1)
    assert revenue == pytest.approx(expected, rel=1e-12, abs=0)


@pytest.mark.parametrize("mode,expected", [
    ("normalize", 0.0), ("pessimistic", 1e-30 / 9), ("optimistic", 1 / 9),
])
def test_tiny_infinite_tail_is_relocated_using_its_underlying_mass(mode, expected):
    raw = primitive([0.0, np.inf], [1.0, 1e-20], n=3)
    distribution = complete(raw, mode, (-1.0, 1e40), (-0.5, 1e10))
    actual = expected_spa_revenue_two_types_from_completed_cdfs(distribution, distribution, 1, 1)
    assert actual == pytest.approx(expected, rel=1e-12, abs=0)


@pytest.mark.parametrize("mode", ["normalize", "pessimistic", "optimistic"])
def test_signed_revenue_does_not_cancel_rare_lower_atoms_against_the_support(mode):
    raw = primitive([-1e20, 0.0], [1e-20, 1.0])
    distribution = complete(raw, mode, (-2e20, 1.0), (-1.5e20, 0.5))
    # The minimum is -1e20 if either of two bidders draws the rare lower atom.
    actual = expected_spa_revenue_two_types_from_completed_cdfs(distribution, distribution, 1, 1)
    assert actual == pytest.approx(-2.0, rel=1e-12)


def test_constructor_normalizes_a_tiny_retained_atom_lost_in_rounded_absolute_levels():
    raw = primitive([-np.inf, 0.5, np.inf], [1.0, 1e-20, 1e-20], n=3)
    assert raw.cdf(0.2) == raw.cdf(0.8) == 1.0
    distribution = complete(raw, "normalize", (0.0, 1.0), (0.2, 0.8))
    assert distribution.diagnostics["interior_mass_target"] == pytest.approx(1e-20 / 3, rel=1e-12, abs=0)
    assert distribution.upper_tail_mass == pytest.approx(1e-20 / 3, rel=1e-12, abs=0)
    np.testing.assert_array_equal(distribution.cdf([-np.inf, 0.2, 0.49, 0.5, 0.8, np.inf]), [0, 0, 0, 1, 1, 1])
    assert np.isnan(distribution.cdf(np.nan))
    assert expected_spa_revenue_two_types_from_completed_cdfs(distribution, distribution, 1, 1) == 0.5


@pytest.mark.parametrize("mode", ["normalize", "pessimistic", "optimistic"])
def test_constructor_midpoints_do_not_overflow_huge_finite_endpoints(mode):
    raw = primitive([1.3e308, 1.5e308], [0.5, 0.5])
    with np.errstate(over="raise", invalid="raise"):
        distribution = complete(raw, mode, (1e308, 1.7e308), (1.1e308, 1.6e308))
        actual = expected_spa_revenue_two_types_from_completed_cdfs(distribution, distribution, 1, 1)
    assert actual == pytest.approx(1.35e308, rel=1e-14)


@pytest.mark.parametrize("mode", ["normalize", "pessimistic", "optimistic"])
@pytest.mark.parametrize("shift", [0.0, -3.0])
def test_closed_atoms_and_nonlinear_primitive_recovery_match_enumerated_auction(mode, shift):
    support = (shift, shift + 1)
    ell, upper = shift + 0.3, shift + 0.8
    nodes = np.array([-np.inf, ell, shift + 0.5, upper, np.inf])
    primitives = [np.array([0.1, 0.2, 0.25, 0.15, 0.3]), np.array([0.2, 0.1, 0.15, 0.25, 0.3])]
    completed, independent_atoms = [], []
    for masses, original_count in zip(primitives, (3, 2)):
        maximum_masses = np.diff(np.r_[0.0, np.cumsum(masses) ** original_count])
        completed.append(complete(primitive(nodes, maximum_masses, original_count), mode, support, (ell, upper)))
        if mode == "normalize":
            expected_values, expected_masses = nodes[1:-1], masses[1:-1] / masses[1:-1].sum()
        else:
            expected_values, expected_masses = nodes.copy(), masses
            expected_values[0] = support[0] if mode == "pessimistic" else ell
            expected_values[-1] = upper if mode == "pessimistic" else support[1]
        independent_atoms.append(list(zip(expected_values, expected_masses)))
    expected = 0.0
    for outcome in product(independent_atoms[0], independent_atoms[0], independent_atoms[1]):
        values, probabilities = zip(*outcome)
        expected += sorted(values)[-2] * np.prod(probabilities)
    actual = expected_spa_revenue_two_types_from_completed_cdfs(*completed, 2, 1)
    assert actual == pytest.approx(expected, abs=1e-13)


def test_generic_completed_step_cdfs_use_the_common_knot_grid():
    def generic(values, masses):
        values, masses = np.asarray(values), np.asarray(masses)
        return SimpleNamespace(
            support_lower_bound=-3.0, support_upper_bound=2.0,
            integration_knots=np.unique(np.r_[-3.0, values, 2.0]),
            cdf=lambda x: np.r_[0.0, np.cumsum(masses)][np.searchsorted(values, x, side="right")],
        )
    first, second = generic([-2, 1], [0.4, 0.6]), generic([-1, 1.5], [0.7, 0.3])
    expected = 0.4 * (-2) + 0.6 * (0.7 * (-1) + 0.3 * 1)
    assert expected_spa_revenue_two_types_from_completed_cdfs(first, second, 1, 1) == pytest.approx(expected)


@pytest.mark.parametrize("invalid", [0, -1, 1.5, np.inf, np.nan, True, "2", [2]])
def test_completed_revenue_keeps_both_types_positive_and_integral(invalid):
    distribution = complete(primitive([0.5], [1.0]), "normalize", (0, 1), (0.2, 0.8))
    with pytest.raises(ValueError, match="positive integers"):
        expected_spa_revenue_two_types_from_completed_cdfs(distribution, distribution, invalid, 1)


def test_completed_revenue_rejects_different_supports():
    distribution = complete(primitive([0.5], [1.0]), "normalize", (0, 1), (0.2, 0.8))
    with pytest.raises(ValueError, match="same value support"):
        expected_spa_revenue_two_types_from_completed_cdfs(
            distribution, replace(distribution, support_upper_bound=2.0), 1, 1,
        )
