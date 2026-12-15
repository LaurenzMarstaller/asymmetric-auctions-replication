import numpy as np

from heterogeneous_auctions.simulation.estimators import GPV_Estimator
from heterogeneous_auctions.simulation.helpers import empirical_pdf_k, triweight_kernel


def test_fast_grid_does_not_clip_out_of_range_mass_into_right_edge_density() -> None:
    x_grid, cdf_grid, dens_grid = GPV_Estimator._fast_cdf_kde_grid(
        bids=np.asarray([0.5, 3.0], dtype=float),
        h=0.05,
        kernel_func=triweight_kernel,
        kernel_support_radius=1.0,
        grid_size=401,
        b_min=0.0,
        b_max=1.0,
        use_fft=True,
    )

    assert np.isclose(x_grid[-1], 1.0)
    assert np.isclose(cdf_grid[-1], 0.5)
    assert dens_grid[-1] < 1e-8


def test_fast_grid_counts_out_of_range_left_mass_in_cdf_but_not_density() -> None:
    x_grid, cdf_grid, dens_grid = GPV_Estimator._fast_cdf_kde_grid(
        bids=np.asarray([-1.0, 0.5], dtype=float),
        h=0.05,
        kernel_func=triweight_kernel,
        kernel_support_radius=1.0,
        grid_size=401,
        b_min=0.0,
        b_max=1.0,
        use_fft=True,
    )

    assert np.isclose(x_grid[0], 0.0)
    assert np.isclose(cdf_grid[0], 0.5)
    assert dens_grid[0] < 1e-8


def test_fast_grid_includes_overlapping_exterior_kernels_with_absolute_denominator() -> None:
    # Exterior finite nodes align with the extended grid, so the convolution
    # should agree with the literal kernel sum up to floating-point error.
    # Infinite nodes retain their probability in the denominator and CDF only.
    sample = np.array([-np.inf, -0.1, 0.5, 1.1, np.inf])
    grid, cdf, density = GPV_Estimator._fast_cdf_kde_grid(
        sample, 0.5, triweight_kernel, 1.0, 1001, 0.0, 1.0, use_fft=True,
    )
    expected = empirical_pdf_k(grid, sample, 0.5, triweight_kernel)
    np.testing.assert_allclose(density, expected, rtol=1e-11, atol=1e-11)
    assert np.isclose(cdf[0], 2 / 5)
    assert np.isclose(cdf[-1], 3 / 5)


def test_fast_grid_cdf_uses_observation_ranks_without_rounding_nodes() -> None:
    sample = np.array([-np.inf, -0.01, 0.0004, 0.5004, 1.01, np.inf])
    grid, cdf, _ = GPV_Estimator._fast_cdf_kde_grid(
        sample, 0.1, triweight_kernel, 1.0, 1001, 0.0, 1.0, use_fft=True,
    )
    np.testing.assert_array_equal(cdf, (sample[None, :] <= grid[:, None]).mean(axis=1))
