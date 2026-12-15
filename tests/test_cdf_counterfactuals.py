"""Independent finite-economy checks for the five CDF counterfactuals."""

from itertools import product

import numpy as np
import pytest

from heterogeneous_auctions.simulation.cdf_counterfactuals import (
    AtomicValueDistribution,
    CDF_METHODS,
    complete_cdf_distribution,
    compute_five_cdf_counterfactuals,
    expected_spa_revenue_from_atoms,
    recover_primitive_atoms,
)
from heterogeneous_auctions.simulation.estimators import AbsoluteProductLimitCDF, PrimitiveValueCDF


def primitive(nodes, maximum_masses, *, n=1, residual=0.0):
    maximum = AbsoluteProductLimitCDF(
        np.array(nodes), np.array(maximum_masses), residual, (0.0, 10.0),
    )
    return PrimitiveValueCDF(maximum, n)


def enumerate_revenue(distribution1, distribution2, n1, n2):
    """Enumerate bidder draws independently of the CDF revenue formula."""
    bidders = [distribution1] * n1 + [distribution2] * n2
    revenue = 0.0
    for indices in product(*(range(len(d.values)) for d in bidders)):
        values = [d.values[i] for d, i in zip(bidders, indices)]
        probability = np.prod([d.masses[i] for d, i in zip(bidders, indices)])
        revenue += sorted(values)[-2] * probability
    return revenue


@pytest.mark.parametrize("n1,n2", [(1, 1), (3, 2), (4, 2), (3, 3), (0, 3), (2, 0)])
def test_exact_spa_matches_independent_enumeration_with_ties_and_negative_values(n1, n2):
    first = AtomicValueDistribution(np.array([-2., 1., 4.]), np.array([.2, .5, .3]))
    second = AtomicValueDistribution(np.array([1., 3.]), np.array([.6, .4]))
    assert expected_spa_revenue_from_atoms(first, second, n1=n1, n2=n2) == pytest.approx(
        enumerate_revenue(first, second, n1, n2), abs=2e-13,
    )


def test_primitive_jumps_are_differences_after_root_and_aggregate_duplicate_nodes():
    raw = primitive([-np.inf, 2., 2., 5., np.inf], [.05, .11, .20, .28, .32], n=2, residual=.04)
    values, masses = recover_primitive_atoms(raw)
    np.testing.assert_array_equal(values, [-np.inf, 2., 5., np.inf])
    np.testing.assert_allclose(masses, [.3, np.sqrt(.4) - .3, np.sqrt(.68) - np.sqrt(.4), 1 - np.sqrt(.68)])
    norm, diag = complete_cdf_distribution(raw, method="normalize", support=(0., 10.))
    np.testing.assert_allclose(norm.masses, masses[1:3] / masses[1:3].sum())
    assert diag["lower_infinite_mass"] == pytest.approx(.3)
    # Normalizing maximum jump masses before taking a root is a different estimator.
    assert norm.cdf(2.) != pytest.approx(np.sqrt(.31 / .59))


def test_five_completions_have_explicit_correct_atom_placements():
    raw = primitive([-np.inf, 3., 5., 7., np.inf], [.2, .2, .25, .25, .1])
    expected = {
        "support_endpoints": ([0., 3., 5., 7., 10.], [.2, .2, .25, .25, .1]),
        "recovered_endpoints": ([3., 5., 7.], [.4, .25, .35]),
        "pessimistic": ([0., 3., 5., 7.], [.2, .2, .25, .35]),
        "optimistic": ([3., 5., 7., 10.], [.4, .25, .25, .1]),
        "normalize": ([3., 5., 7.], np.array([.2, .25, .25]) / .7),
    }
    for method, (values, masses) in expected.items():
        completed, diag = complete_cdf_distribution(raw, method=method, support=(0., 10.))
        np.testing.assert_allclose(completed.values, values)
        np.testing.assert_allclose(completed.masses, masses)
        assert diag["completed_total_mass"] == pytest.approx(1.)
        assert diag["retained_mass"] == pytest.approx(.7)


def test_support_clipping_matches_raw_cdf_integral_including_finite_exterior_nodes():
    raw1 = primitive([-np.inf, -2., 2., 6., 13., np.inf], [.1, .1, .25, .25, .2, .1])
    raw2 = primitive([-np.inf, 0., 3., 8., 10., np.inf], [.15, .05, .2, .3, .2, .1])
    completed = [complete_cdf_distribution(raw, method="support_endpoints", support=(0., 10.))[0]
                 for raw in (raw1, raw2)]
    knots = np.array([0., 2., 3., 6., 8., 10.])
    p, q = raw1.cdf(knots[:-1]), raw2.cdf(knots[:-1])
    second = p**3 * q**2 + 3*(1-p)*p**2*q**2 + 2*(1-q)*q*p**3
    direct = np.dot(np.diff(knots), 1-second)
    assert expected_spa_revenue_from_atoms(*completed, n1=3, n2=2) == pytest.approx(direct)
    np.testing.assert_allclose(completed[0].cdf(knots[:-1]), raw1.cdf(knots[:-1]))
    assert completed[0].cdf(10.) == 1.
    assert raw1.cdf(10.) == pytest.approx(.7)
    recovered, diag = complete_cdf_distribution(raw1, method="recovered_endpoints", support=(0., 10.))
    assert recovered.values[0] == -2.
    assert recovered.values[-1] == 13.
    assert diag["finite_mass_above_support"] == pytest.approx(.2)


def test_completion_bounds_keep_original_endpoint_jumps_and_exclude_exterior_finite_nodes():
    raw = primitive([-1., 0., 2., 4., 10., 12.], [.1, .1, .2, .3, .1, .2])
    pessimistic, diag = complete_cdf_distribution(raw, method="pessimistic", support=(0., 10.))
    optimistic, _ = complete_cdf_distribution(raw, method="optimistic", support=(0., 10.))
    np.testing.assert_allclose(pessimistic.values, [0., 2., 4.])
    np.testing.assert_allclose(pessimistic.masses, [.2, .2, .6])
    np.testing.assert_allclose(optimistic.values, [2., 4., 10.])
    np.testing.assert_allclose(optimistic.masses, [.4, .3, .3])
    assert diag["lower_tail_mass"] == pytest.approx(raw.cdf(np.nextafter(2., -np.inf)))
    assert diag["upper_tail_mass"] == pytest.approx(1-raw.cdf(4.))
    assert diag["completion_is_limit"] is True


def test_no_finite_mass_is_a_recorded_failure_but_support_completion_survives():
    raw = primitive([-np.inf, np.inf], [.4, .6])
    result = compute_five_cdf_counterfactuals(raw, raw, support=(0., 10.), compositions={"baseline": (3, 2)})
    assert set(result["errors"]) == set(CDF_METHODS) - {"support_endpoints"}
    for mode in result["errors"]:
        assert np.isnan(result["revenues"]["baseline"][mode])
    distribution = AtomicValueDistribution(np.array([0., 10.]), np.array([.4, .6]))
    assert result["revenues"]["baseline"]["support_endpoints"] == pytest.approx(
        enumerate_revenue(distribution, distribution, 3, 2),
    )


def test_empty_observed_trimmed_region_preserves_cdfs_for_support_completion():
    from heterogeneous_auctions.simulation.estimators import GPV_Estimator_Two_Types_Winner_Only

    # The trimmed interval exists, but the two bid clusters leave no nodes in it.
    bids = np.array([.1, .1, .2, .2, 1.8, 1.8, 1.9, 1.9])
    fit = GPV_Estimator_Two_Types_Winner_Only(kernel="triweight").fit(
        (bids, np.tile([1, 2], 4)), I=5, n1=3, n2=2, h_r=.3,
        grid_size=100, v_grid_min=0., v_grid_max=2.6,
    )
    lower, upper = fit.trim_bid_bounds_by_type[1]
    assert lower < upper and not np.any((bids >= lower) & (bids <= upper))
    assert not np.isfinite(fit.v1_nodes).any()
    assert not np.isfinite(fit.v2_nodes).any()
    result = compute_five_cdf_counterfactuals(
        fit.primitive_cdf_by_type[1], fit.primitive_cdf_by_type[2],
        support=(.05, 2.5), compositions={"baseline": (3, 2)},
    )
    assert set(result["errors"]) == set(CDF_METHODS) - {"support_endpoints"}
    assert .05 <= result["revenues"]["baseline"]["support_endpoints"] <= 2.5
    assert np.isnan(result["revenues"]["baseline"]["normalize"])


def test_one_interior_atom_is_supported_without_inventing_a_trimming_interval():
    raw = primitive([-np.inf, 5., np.inf], [.2, .5, .3])
    result = compute_five_cdf_counterfactuals(raw, raw, support=(0., 10.), compositions={"baseline": (3, 2)})
    assert not result["errors"]
    assert result["revenues"]["baseline"]["normalize"] == 5.
    assert result["revenues"]["baseline"]["recovered_endpoints"] == 5.
    estimates = result["revenues"]["baseline"]
    assert estimates["pessimistic"] <= estimates["support_endpoints"] <= estimates["optimistic"]


def test_zero_mass_nodes_are_not_recovered_endpoints():
    raw = primitive([-10., 3., 7., 20.], [0., .4, .6, 0.])
    recovered, diag = complete_cdf_distribution(raw, method="recovered_endpoints", support=(0., 10.))
    np.testing.assert_array_equal(recovered.values, [3., 7.])
    assert diag["finite_lower"] == 3.
    assert diag["finite_upper"] == 7.


@pytest.mark.parametrize("composition", [(1.5, 2), (-1, 3), (True, 2), (1, 0), (np.inf, 2)])
def test_invalid_counterfactual_counts_fail_loudly(composition):
    raw = primitive([2., 4.], [.5, .5])
    with pytest.raises(ValueError):
        compute_five_cdf_counterfactuals(raw, raw, support=(0., 10.), compositions={"bad": composition})


@pytest.mark.parametrize("support", [(1., 1.), (10., 0.), (-np.inf, 10.), (np.nan, 10.), (0.,)])
def test_invalid_support_fails_loudly(support):
    raw = primitive([2., 4.], [.5, .5])
    with pytest.raises(ValueError):
        compute_five_cdf_counterfactuals(raw, raw, support=support, compositions={"baseline": (3, 2)})


def test_counterfactual_composition_never_changes_recovered_primitive_weights():
    raw1 = primitive([-np.inf, 3., 7., np.inf], [.1, .3, .4, .2], n=3)
    raw2 = primitive([-np.inf, 2., 8., np.inf], [.2, .2, .5, .1], n=2)
    compositions = {"baseline": (3, 2), "add_type1": (4, 2), "add_type2": (3, 3)}
    result = compute_five_cdf_counterfactuals(raw1, raw2, support=(0., 10.), compositions=compositions)
    assert not result["errors"]
    for method in CDF_METHODS:
        d1, _ = complete_cdf_distribution(raw1, method=method, support=(0., 10.))
        d2, _ = complete_cdf_distribution(raw2, method=method, support=(0., 10.))
        for name, (n1, n2) in compositions.items():
            assert result["revenues"][name][method] == pytest.approx(enumerate_revenue(d1, d2, n1, n2))


def test_recovered_endpoint_revenue_can_exceed_support_completion_bounds():
    raw = primitive([-np.inf, 3., 100., np.inf], [.1, .2, .5, .2])
    result = compute_five_cdf_counterfactuals(raw, raw, support=(0., 10.), compositions={"baseline": (3, 2)})
    estimates = result["revenues"]["baseline"]
    assert estimates["recovered_endpoints"] > estimates["optimistic"]
    assert estimates["pessimistic"] <= estimates["support_endpoints"] <= estimates["optimistic"]


@pytest.mark.parametrize("tail,large", [(1e-9, 1e18), (1e-20, 1e40), (1e-100, 1e200)])
def test_rare_huge_upper_atom_is_not_lost_by_subtracting_cdf_from_one(tail, large):
    distribution = AtomicValueDistribution(np.array([0., large]), np.array([1-tail, tail]))
    assert distribution.survival(0.) == tail
    # With two bidders the second highest is the minimum, which is large only
    # if both draw the rare upper atom. The expected revenue is exactly one.
    assert expected_spa_revenue_from_atoms(distribution, distribution, n1=1, n2=1) == pytest.approx(1.)
    assert expected_spa_revenue_from_atoms(distribution, distribution, n1=2, n2=0) == pytest.approx(1.)
    assert expected_spa_revenue_from_atoms(distribution, distribution, n1=0, n2=2) == pytest.approx(1.)


def test_binomial_tail_formula_keeps_rare_events_with_three_bidders():
    tail, large = 1e-9, 1e18
    distribution = AtomicValueDistribution(np.array([0., large]), np.array([1-tail, tail]))
    expected = large * (3*tail**2 - 2*tail**3)
    for n1, n2 in ((3, 0), (0, 3), (1, 2), (2, 1)):
        assert expected_spa_revenue_from_atoms(distribution, distribution, n1=n1, n2=n2) == pytest.approx(expected)


def test_pro_review_five_bidder_rare_huge_atom_reproducer():
    tail, large = 1e-9, 1e18
    distribution = AtomicValueDistribution(np.array([1., large]), np.array([1-tail, tail]))
    at_least_two = 10*tail**2 - 20*tail**3 + 15*tail**4 - 4*tail**5
    expected = 1. + (large-1.)*at_least_two
    assert expected == pytest.approx(10.99999998)
    assert expected_spa_revenue_from_atoms(distribution, distribution, n1=3, n2=2) == pytest.approx(
        expected, rel=1e-14,
    )


def test_rare_huge_negative_atom_does_not_cancel_against_support_minimum():
    tail, large = 1e-20, 1e20
    distribution = AtomicValueDistribution(np.array([-large, 0.]), np.array([tail, 1-tail]))
    # At least one bidder draws the rare lower value: probability 2p-p^2.
    expected = -large * (2*tail-tail**2)
    assert expected_spa_revenue_from_atoms(distribution, distribution, n1=1, n2=1) == pytest.approx(expected)


def test_finite_signed_support_span_does_not_overflow():
    distribution = AtomicValueDistribution(np.array([-1e308, 1e308]), np.array([.5, .5]))
    assert expected_spa_revenue_from_atoms(distribution, distribution, n1=1, n2=1) == pytest.approx(-5e307)


def test_tiny_maximum_jump_survives_primitive_root_transformation():
    tail = 1e-20
    raw = primitive([0., 1e40], [1-tail, tail], n=3)
    values, masses = recover_primitive_atoms(raw)
    np.testing.assert_array_equal(values, [0., 1e40])
    assert masses[-1] == pytest.approx(tail/3, rel=1e-14, abs=0)
    completed, _ = complete_cdf_distribution(raw, method="recovered_endpoints", support=(0., 1.))
    assert completed.values[-1] == 1e40
    assert expected_spa_revenue_from_atoms(completed, completed, n1=1, n2=1) == pytest.approx(1/9)


def test_tiny_prefix_and_normal_jump_do_not_overflow_the_primitive_root_difference():
    prefix = np.nextafter(0., 1.)
    raw = primitive([-np.inf, 1.], [prefix, 1.], n=3)
    with np.errstate(over="raise", invalid="raise"):
        values, masses = recover_primitive_atoms(raw)
    np.testing.assert_array_equal(values, [-np.inf, 1.])
    assert masses[0] == pytest.approx(prefix**(1/3), rel=1e-14, abs=0)
    assert masses[1] == 1.


def test_underflowed_primitive_increment_cannot_determine_a_finite_endpoint():
    raw = primitive([1., 2.], [1., np.nextafter(0., 1.)], n=3)
    values, masses = recover_primitive_atoms(raw)
    np.testing.assert_array_equal(values, [1.])
    np.testing.assert_array_equal(masses, [1.])
    completed, diagnostics = complete_cdf_distribution(raw, method="recovered_endpoints", support=(0., 3.))
    assert diagnostics["finite_upper"] == 1.
    np.testing.assert_array_equal(completed.values, [1.])
