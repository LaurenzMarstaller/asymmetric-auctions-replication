"""Check SPA revenue against explicitly enumerated auction outcomes.

Run with: python -m unittest discover -s tests -v
"""

from itertools import product
from math import fsum, prod
import unittest

import numpy as np

from heterogeneous_auctions.simulation.cdf_counterfactuals import (
    AtomicValueDistribution,
    CDF_METHODS,
    complete_cdf_distribution,
    compute_five_cdf_counterfactuals,
    expected_spa_revenue_from_atoms,
)
from heterogeneous_auctions.simulation.estimators import (
    AbsoluteProductLimitCDF,
    PrimitiveValueCDF,
)


def enumerated_revenue(distribution1, distribution2, n1, n2):
    """Independent oracle: list every auction and its second-highest value."""
    type1 = list(zip(distribution1.values, distribution1.masses))
    type2 = list(zip(distribution2.values, distribution2.masses))
    contributions = []
    for outcome in product(*([type1] * n1 + [type2] * n2)):
        values, probabilities = zip(*outcome)
        contributions.append(sorted(values)[-2] * prod(probabilities))
    return fsum(contributions)


class SPARevenueTests(unittest.TestCase):
    def assert_revenue(self, distribution1, distribution2, n1, n2, expected):
        actual = expected_spa_revenue_from_atoms(
            distribution1, distribution2, n1=n1, n2=n2,
        )
        np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=1e-14)

    def test_asymmetric_auctions_against_enumeration(self):
        rng = np.random.default_rng(20261216)
        for sample in range(12):
            # Discrete locations deliberately permit ties within and across types.
            distributions = [
                AtomicValueDistribution(rng.integers(-4, 6, 3), rng.dirichlet(np.ones(3)))
                for _ in range(2)
            ]
            for n1, n2 in ((1, 1), (3, 2), (4, 2), (3, 3), (0, 3), (3, 0)):
                with self.subTest(sample=sample, n1=n1, n2=n2):
                    expected = enumerated_revenue(*distributions, n1, n2)
                    self.assert_revenue(*distributions, n1, n2, expected)

    def test_singleton_supports_and_ties(self):
        for value in (-3.0, 0.0, 2.5):
            distribution = AtomicValueDistribution([value], [1.0])
            for n1, n2 in ((1, 1), (3, 2), (0, 2), (2, 0)):
                with self.subTest(value=value, n1=n1, n2=n2):
                    self.assert_revenue(distribution, distribution, n1, n2, value)

    def test_absent_type_does_not_change_revenue(self):
        active = AtomicValueDistribution([1.0, 3.0], [0.5, 0.5])
        absent = AtomicValueDistribution([-100.0, 100.0], [0.2, 0.8])
        # With two active bidders, the second highest is their minimum.
        self.assert_revenue(active, absent, 2, 0, 1.5)
        self.assert_revenue(absent, active, 0, 2, 1.5)

    def test_tiny_upper_tail_can_have_material_revenue(self):
        probability, high_value = 1e-20, 1e40
        distribution = AtomicValueDistribution([0.0, high_value], [1.0, probability])
        # At least two of three bidders must draw the high value.
        expected = high_value * (3 * probability**2 - 2 * probability**3)
        self.assert_revenue(distribution, distribution, 3, 0, expected)
        self.assert_revenue(distribution, distribution, 1, 2, expected)
        self.assert_revenue(distribution, distribution, 1, 1, high_value * probability**2)

    def test_tiny_lower_tail_can_have_material_negative_revenue(self):
        probability, low_value = 1e-20, -1e40
        distribution = AtomicValueDistribution([low_value, 0.0], [probability, 1.0])
        expected = low_value * (3 * probability**2 - 2 * probability**3)
        self.assert_revenue(distribution, distribution, 0, 3, expected)
        self.assert_revenue(distribution, distribution, 2, 1, expected)

    def test_large_signed_support_avoids_overflow(self):
        distribution = AtomicValueDistribution([-1e308, 1e308], [0.5, 0.5])
        self.assert_revenue(distribution, distribution, 1, 1, -5e307)

    def test_invalid_bidder_counts(self):
        distribution = AtomicValueDistribution([1.0], [1.0])
        for n1, n2 in ((0, 0), (1, 0), (-1, 3), (1.5, 2), (True, 2), (np.nan, 2)):
            with self.subTest(n1=n1, n2=n2), self.assertRaises(ValueError):
                expected_spa_revenue_from_atoms(distribution, distribution, n1=n1, n2=n2)

    def test_five_completion_methods_and_three_compositions(self):
        cdfs = [
            PrimitiveValueCDF(
                AbsoluteProductLimitCDF(
                    value_nodes=[-np.inf, low, high, np.inf],
                    jump_masses=weights,
                    lower_residual_mass=0.0,
                    reliable_bounds=(low, high),
                ),
                n_bidders=count,
            )
            for low, high, weights, count in (
                (0.5, 1.5, [0.1, 0.35, 0.4, 0.15], 3),
                (0.7, 1.9, [0.05, 0.4, 0.35, 0.2], 2),
            )
        ]
        support = (0.05, 2.5)
        compositions = {"baseline": (3, 2), "add_type1": (4, 2), "add_type2": (3, 3)}
        results = compute_five_cdf_counterfactuals(*cdfs, support=support, compositions=compositions)
        self.assertEqual(results["errors"], {})
        for method in CDF_METHODS:
            completed = [complete_cdf_distribution(cdf, method=method, support=support)[0] for cdf in cdfs]
            for name, (n1, n2) in compositions.items():
                with self.subTest(method=method, composition=name):
                    expected = enumerated_revenue(*completed, n1, n2)
                    np.testing.assert_allclose(
                        results["revenues"][name][method], expected, rtol=2e-13, atol=1e-14,
                    )


if __name__ == "__main__":
    unittest.main()
