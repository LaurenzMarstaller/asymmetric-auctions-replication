from __future__ import annotations

import numpy as np
import pytest

from heterogeneous_auctions.simulation import counterfactuals_from_fit as cf


@pytest.mark.parametrize("bids,reason", [
    ([-0.1, 0.5, 0.8, 1.0], "bid_below_support=0.6"),
    ([0.4, 0.9, 0.8, 1.0], "bid_above_value=0.1"),
    ([0.4, 0.6, 0.55, 0.7], "monotonicity_drop=0.05"),
    ([0.4, np.nan, 0.8, 1.0], "nonfinite bids"),
    ([0.4, np.inf, 0.8, 1.0], "nonfinite bids"),
])
def test_bid_cdf_rejects_invalid_strategies_instead_of_repairing(bids, reason):
    v = np.array([0.5, 0.8, 1.0, 1.2])
    original = np.asarray(bids)
    with pytest.raises(ValueError, match=reason):
        cf.bid_cdf_from_value_pdf_and_strategy(v, np.ones_like(v), lambda x: original)
    np.testing.assert_array_equal(original, bids)


def test_nonfinite_bid_is_rejected_even_at_zero_probability_node():
    with pytest.raises(ValueError, match="nonfinite bids"):
        cf.bid_cdf_from_value_pdf_and_strategy(
            np.array([0.5, 1.0, 1.5]), np.array([1.0, 0.0, 1.0]),
            lambda x: np.array([0.4, np.nan, 1.0]),
        )


def test_tolerated_violations_are_flagged_and_used_unchanged_with_all_mass():
    v = np.array([0.0, 0.8, 1.0, 1.2])
    bids = np.array([-5e-7, 0.6, 0.6 - 5e-7, 1.2 + 5e-7])
    original = bids.copy()
    with pytest.warns(RuntimeWarning, match="bids are unchanged"):
        b, G, _ = cf.bid_cdf_from_value_pdf_and_strategy(v, np.ones_like(v), lambda x: bids)
    np.testing.assert_array_equal(b, np.sort(original))
    # Uniform-value mass is the length of each bid's preimage. The small
    # declining segment remains present, rather than being monotonized.
    left_length = .8 * (bids[2] - bids[0]) / (bids[1] - bids[0])
    right_length = .2 * (bids[1] - bids[2]) / (bids[3] - bids[2])
    np.testing.assert_allclose(G, [0, left_length / 1.2, (1 + right_length) / 1.2, 1])
    np.testing.assert_array_equal(bids, original)
    diag = cf._validate_fpa_bid_values(v, bids)
    assert diag["has_economic_violation"] and diag["has_monotonicity_violation"]
    with pytest.raises(ValueError, match="violates economic bounds or monotonicity"):
        cf.bid_cdf_from_value_pdf_and_strategy(
            v, np.ones_like(v), lambda x: bids, strategy_tolerance=0.0,
        )


def test_monotonicity_tolerance_does_not_hide_accumulated_declines():
    v = np.linspace(0.5, 1.5, 11)
    bids = 0.4 - np.arange(v.size) * 2e-6
    with pytest.raises(ValueError, match="monotonicity_drop=2e-05"):
        cf.bid_cdf_from_value_pdf_and_strategy(v, np.ones_like(v), lambda x: bids)


def test_valid_plateaus_keep_bids_and_combine_their_original_mass():
    v = np.array([0.5, 1.0, 1.5, 2.0])
    bids = np.array([0.5, 0.7, 0.7, 1.2])
    b, G, cdf = cf.bid_cdf_from_value_pdf_and_strategy(v, np.ones_like(v), lambda x: bids)
    np.testing.assert_array_equal(b, [0.5, 0.7, 1.2])
    np.testing.assert_allclose(G, [0, 2 / 3, 1.0])
    assert cdf(np.nextafter(.7, -np.inf)) == pytest.approx(1 / 3)


@pytest.mark.parametrize("tolerance", [-1.0, np.nan, np.inf])
def test_invalid_strategy_tolerance_is_rejected(tolerance):
    v = np.array([0.5, 1.0, 1.5])
    with pytest.raises(ValueError, match="tolerance must be finite and nonnegative"):
        cf.bid_cdf_from_value_pdf_and_strategy(
            v, np.ones_like(v), lambda x: 0.8 * x, strategy_tolerance=tolerance,
        )
