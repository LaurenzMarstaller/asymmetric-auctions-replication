import numpy as np
import pytest

from heterogeneous_auctions.simulation.dgp import Heterogeneous_GPV_DGP
from heterogeneous_auctions.simulation.estimators import (
    AbsoluteProductLimitCDF,
    GPV_Estimator_Two_Types,
    GPV_Estimator_Two_Types_Winner_Only,
    PrimitiveValueCDF,
)
from heterogeneous_auctions.simulation.helpers import triweight_kernel


def test_primitive_cdf_uses_absolute_product_limit_mass() -> None:
    maximum_cdf = AbsoluteProductLimitCDF(
        value_nodes=np.array([-np.inf, 1.0, 2.0, np.inf]),
        jump_masses=np.array([0.10, 0.20, 0.30, 0.20]),
        lower_residual_mass=0.20,
        reliable_bounds=(0.9, 2.1),
    )
    primitive_cdf = PrimitiveValueCDF(maximum_cdf=maximum_cdf, n_bidders=2)

    ell = 1.0
    u = 2.1
    lower_mass = primitive_cdf.cdf(ell)
    upper_mass = 1.0 - primitive_cdf.cdf(u)

    # At a finite cutoff, the lower residual and -inf jump are included, while
    # the +inf jump remains in the upper tail.  No division by the 0.8 jump
    # total occurs.
    assert np.isclose(lower_mass, np.sqrt(0.20 + 0.10 + 0.20))
    assert np.isclose(upper_mass, 1.0 - np.sqrt(0.20 + 0.10 + 0.20 + 0.30))
    assert not np.isclose(lower_mass, np.sqrt((0.10 + 0.20) / 0.80))
    assert np.isclose(primitive_cdf.cdf(np.inf), 1.0)
    assert primitive_cdf.reliable_bounds == (0.9, 2.1)


def test_winner_only_estimator_exposes_direct_primitive_cdfs() -> None:
    n1, n2 = 3, 2
    dgp = Heterogeneous_GPV_DGP(
        mu1=0.0,
        sigma1=1.0,
        mu2=1.0,
        sigma2=1.0,
        a=0.05,
        b=2.5,
        n1=n1,
        n2=n2,
        n_grid=500,
        dist_family1="trunc_lognormal",
        dist_family2="trunc_lognormal",
    )
    estimator = GPV_Estimator_Two_Types(kernel="triweight")
    estimator.fit(
        dgp.sample(L=500, I=n1 + n2, seed=7, winner_only=True),
        n1 + n2,
        n1=n1,
        n2=n2,
        v_grid_min=0.0,
        v_grid_max=2.6,
        grid_size=500,
        winner_only=True,
    )

    assert estimator.product_limit_max_cdf_by_type is not None
    assert estimator.primitive_cdf_by_type is not None
    assert estimator.reliable_value_bounds_by_type == estimator.trim_pseudo_bounds_by_type

    for type_id in (1, 2):
        maximum_cdf = estimator.product_limit_max_cdf_by_type[type_id]
        primitive_cdf = estimator.primitive_cdf_by_type[type_id]
        levels = primitive_cdf.cdf(np.array([-np.inf, 0.9, 2.1, np.inf]))

        assert np.isclose(maximum_cdf.lower_residual_mass + maximum_cdf.total_jump_mass, 1.0)
        assert np.all(np.diff(levels) >= -1e-12)
        assert np.isclose(levels[-1], 1.0)
        assert primitive_cdf.reliable_bounds == estimator.trim_pseudo_bounds_by_type[type_id]


def test_winner_only_density_and_tail_masses_use_absolute_cdf() -> None:
    # The first observed winner is type 1, so type 2 has positive unresolved
    # lower-tail mass. Normalizing its observed jumps would change its density.
    bids = np.linspace(0.1, 1.0, 30)
    groups = np.tile([1, 2], 15)
    estimator = GPV_Estimator_Two_Types_Winner_Only().fit(
        (bids, groups), 5, n1=3, n2=2, h_r=0.08,
        bid_interior_bounds=(0.25, 0.85),
        v_grid_min=0.0, v_grid_max=2.0, grid_size=150,
    )
    assert estimator.product_limit_max_cdf_by_type[2].lower_residual_mass > 0.1

    for type_id, n, h, density in (
        (1, 3, estimator.h_fstar1, estimator.f1_on_v_grid),
        (2, 2, estimator.h_fstar2, estimator.f2_on_v_grid),
    ):
        maximum = estimator.product_limit_max_cdf_by_type[type_id]
        finite = np.isfinite(maximum.value_nodes)
        kernel_values = triweight_kernel(
            (estimator.v_grid[:, None] - maximum.value_nodes[finite]) / h
        )
        f_max = kernel_values @ maximum.jump_masses[finite] / h
        F_max = maximum.cdf(estimator.v_grid)
        expected = np.zeros_like(F_max)
        positive = F_max > 0
        expected[positive] = f_max[positive] / n * F_max[positive] ** (1.0 / n - 1.0)
        np.testing.assert_allclose(density, expected, rtol=1e-12, atol=1e-12)

        # Maximum KDE integrates to the absolute finite jump mass, rather
        # than that mass divided by the observed-jump total.
        fine_grid = np.linspace(
            maximum.value_nodes[finite].min() - h,
            maximum.value_nodes[finite].max() + h,
            10001,
        )
        f_max_fine = triweight_kernel(
            (fine_grid[:, None] - maximum.value_nodes[finite]) / h
        ) @ maximum.jump_masses[finite] / h
        np.testing.assert_allclose(
            np.trapezoid(f_max_fine, fine_grid), maximum.jump_masses[finite].sum(), atol=1e-9
        )

        lower_max = maximum.lower_residual_mass + maximum.jump_masses[
            np.isneginf(maximum.value_nodes)
        ].sum()
        upper_max = maximum.jump_masses[np.isposinf(maximum.value_nodes)].sum()
        masses = estimator.counterfactual_tail_masses_by_type[type_id]
        np.testing.assert_allclose(masses["lower_mass"], lower_max ** (1.0 / n))
        np.testing.assert_allclose(masses["upper_mass"], 1.0 - (1.0 - upper_max) ** (1.0 / n))


def test_unobserved_winner_type_retains_unit_lower_residual() -> None:
    bids = np.linspace(0.1, 1.0, 30)
    estimator = GPV_Estimator_Two_Types_Winner_Only().fit(
        (bids, np.ones(bids.size, dtype=int)), 5, n1=3, n2=2,
        h_r=0.08, v_grid_min=0.0, v_grid_max=2.0,
    )
    maximum = estimator.product_limit_max_cdf_by_type[2]
    assert maximum.lower_residual_mass == 1.0
    np.testing.assert_array_equal(estimator.f2_on_v_grid, 0.0)
    np.testing.assert_array_equal(maximum.cdf(estimator.v_grid), 1.0)
    assert estimator.counterfactual_tail_masses_by_type[2]["lower_mass"] == 1.0


def test_tail_metadata_includes_failed_interior_inverse_mass() -> None:
    bids = np.arange(1, 11) / 10
    groups = np.where(np.arange(10) < 5, 1, 2)
    estimator = GPV_Estimator_Two_Types_Winner_Only().fit(
        (bids, groups), 2, n1=1, n2=1, h_r=0.05,
        v_grid_min=0.0, v_grid_max=2.0, exact_smoothing=True,
    )
    for type_id, expected_upper in ((1, 0.8), (2, 0.5)):
        maximum = estimator.product_limit_max_cdf_by_type[type_id]
        metadata = estimator.counterfactual_tail_masses_by_type[type_id]
        upper = maximum.jump_masses[np.isposinf(maximum.value_nodes)].sum()
        lower = maximum.lower_residual_mass + maximum.jump_masses[
            np.isneginf(maximum.value_nodes)
        ].sum()
        assert upper == pytest.approx(expected_upper)
        assert metadata["winner_upper_mass"] == pytest.approx(upper)
        assert metadata["upper_mass"] == pytest.approx(upper)
        assert metadata["lower_mass"] == pytest.approx(lower)
        assert metadata["interior_mass"] == pytest.approx(1.0 - lower - upper)


def test_singleton_finite_mass_declares_density_unavailable_but_preserves_cdf() -> None:
    bids = np.linspace(0.1, 1.0, 30)
    groups = np.ones(30, dtype=int)
    groups[15] = 2
    estimator = GPV_Estimator_Two_Types_Winner_Only()
    estimator.fit(
        (bids, np.tile([1, 2], 15)), 5, n1=3, n2=2, h_r=0.08,
        v_grid_min=0.0, v_grid_max=2.0, exact_smoothing=True,
    )
    assert estimator.f2_on_v_grid is not None
    with pytest.raises(ValueError, match="Type 2 density is unavailable"):
        estimator.fit(
            (bids, groups), 5, n1=3, n2=2, h_r=0.08,
            v_grid_min=0.0, v_grid_max=2.0, exact_smoothing=True,
        )
    maximum = estimator.product_limit_max_cdf_by_type[2]
    assert maximum.jump_masses[np.isfinite(maximum.value_nodes)].sum() == pytest.approx(1 / 16)
    assert estimator.primitive_cdf_by_type[2].cdf(np.inf) == pytest.approx(1.0)
    assert estimator.f2_on_v_grid is None
