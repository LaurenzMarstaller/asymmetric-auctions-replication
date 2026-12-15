import numpy as np
import pytest

from heterogeneous_auctions.simulation.estimators import (
    GPV_Estimator_Two_Types,
    GPV_Estimator_Two_Types_Winner_Only,
)
from heterogeneous_auctions.simulation.helpers import triweight_kernel


class ExactKernelWinnerOnly(GPV_Estimator_Two_Types_Winner_Only):
    @staticmethod
    def _smooth_reverse_hazard_grid(
        b_eval, nodes, increments, h, kernel_func, kernel_support_radius, grid_size=10000
    ):
        return GPV_Estimator_Two_Types_Winner_Only._smooth_reverse_hazard(
            b_eval, nodes, increments, h, kernel_func
        )


@pytest.mark.parametrize("estimator_class,tolerance", [
    (ExactKernelWinnerOnly, 1e-12),
    # The production path bins bids on 10,000 points before interpolation.
    (GPV_Estimator_Two_Types_Winner_Only, 1e-3),
])
def test_pseudo_values_use_subdensity_over_exact_empirical_cdf(estimator_class, tolerance) -> None:
    bids = np.array([0.1, 0.2, 0.2, 0.35, 0.5, 0.5, 0.65, 0.8, 0.95, 1.0])
    groups = np.array([1, 1, 2, 2, 1, 2, 1, 2, 1, 2])
    h = 0.15
    estimator = estimator_class().fit(
        (bids, groups), 5, n1=3, n2=2, h_r=h,
        v_grid_min=0.0, v_grid_max=2.0,
    )
    nodes = np.unique(bids)
    bounds = estimator.trim_bid_bounds_by_type[1]
    evaluation = np.concatenate((nodes, bounds))
    H = (bids[None, :] <= evaluation[:, None]).mean(axis=1)
    kernel_values = triweight_kernel((evaluation[:, None] - bids) / h)
    r1 = (kernel_values[:, groups == 1].sum(axis=1) / (bids.size * h)) / H
    r2 = (kernel_values[:, groups == 2].sum(axis=1) / (bids.size * h)) / H
    expected1 = evaluation + 1.0 / ((2.0 / 3.0) * r1 + r2)
    expected2 = evaluation + 1.0 / (r1 + 0.5 * r2)
    retained = (nodes >= bounds[0]) & (nodes <= bounds[1])
    for actual, expected, type_id in (
        (estimator.v1_nodes, expected1, 1),
        (estimator.v2_nodes, expected2, 2),
    ):
        np.testing.assert_allclose(actual[retained], expected[:-2][retained], rtol=tolerance)
        np.testing.assert_allclose(estimator.trim_pseudo_bounds_by_type[type_id], expected[-2:], rtol=tolerance)
        assert np.all(np.isneginf(actual[nodes < bounds[0]]))
        assert np.all(np.isposinf(actual[nodes > bounds[1]]))


def test_default_bandwidth_and_random_trim_use_pooled_winning_bids() -> None:
    bids = np.linspace(0.1, 1.0, 40)
    groups = np.where(np.arange(bids.size) % 3 == 0, 2, 1)
    scalar = 1.3
    estimator = GPV_Estimator_Two_Types_Winner_Only().fit(
        (bids, groups), 5, n1=3, n2=2, bandwidth_scalar=scalar,
        v_grid_min=0.0, v_grid_max=2.0,
    )
    expected_h = scalar * 1.06 * np.std(bids, ddof=1) * bids.size ** (-1.0 / 5.0)
    assert estimator.h_r == pytest.approx(expected_h)
    assert estimator.h_r1 == estimator.h_r2 == estimator.h_r
    for bounds in estimator.trim_bid_bounds_by_type.values():
        np.testing.assert_allclose(bounds, [bids.min() + expected_h, bids.max() - expected_h])
    assert not np.isclose(estimator.h_fstar1, estimator.h_fstar2)


@pytest.mark.parametrize("fixed,expected", [
    ((0.25, 0.8), (0.25, 0.8)),
    ((0.12, 0.99), (0.18, 0.92)),
])
def test_wrapper_intersects_fixed_interior_with_common_random_trim(fixed, expected) -> None:
    bids = np.linspace(0.1, 1.0, 30)
    estimator = GPV_Estimator_Two_Types().fit(
        (bids, np.tile([1, 2], 15)), 5, n1=3, n2=2, winner_only=True,
        h_r=0.08, bid_interior_bounds=fixed, v_grid_min=0.0, v_grid_max=2.0,
    )
    assert estimator.bid_interior_bounds == fixed
    for bounds in estimator.trim_bid_bounds_by_type.values():
        np.testing.assert_allclose(bounds, expected)
    for pseudo_values in (estimator.v1_nodes, estimator.v2_nodes):
        assert np.all(np.isneginf(pseudo_values[bids < expected[0]]))
        assert np.all(np.isposinf(pseudo_values[bids > expected[1]]))


@pytest.mark.parametrize("fixed", [(0.8, 0.2), (0.2, np.inf), (0.2,), (1.1, 1.2)])
def test_invalid_or_empty_fixed_interior_is_rejected(fixed) -> None:
    bids = np.linspace(0.1, 1.0, 30)
    with pytest.raises(ValueError, match="bid_interior_bounds|bid interior is empty"):
        GPV_Estimator_Two_Types_Winner_Only().fit(
            (bids, np.tile([1, 2], 15)), 5, n1=3, n2=2, h_r=0.08,
            bid_interior_bounds=fixed, v_grid_min=0.0, v_grid_max=2.0,
        )


def test_legacy_bandwidth_aliases_must_specify_one_common_value() -> None:
    bids = np.linspace(0.1, 1.0, 30)
    fit_args = dict(n1=3, n2=2, v_grid_min=0.0, v_grid_max=2.0)
    data = (bids, np.tile([1, 2], 15))
    estimator = GPV_Estimator_Two_Types_Winner_Only().fit(
        data, 5, h_gstar1=0.08, h_gstar2=0.08, **fit_args
    )
    assert estimator.h_r == 0.08
    with pytest.raises(ValueError, match="one common first-step bandwidth"):
        GPV_Estimator_Two_Types_Winner_Only().fit(
            data, 5, h_gstar1=0.08, h_gstar2=0.1, **fit_args
        )
