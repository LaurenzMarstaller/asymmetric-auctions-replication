"""Compact kernel support must survive FFT rounding before inverse bidding."""
import numpy as np
import pytest

from heterogeneous_auctions.simulation.estimators import GPV_Estimator_Two_Types_Winner_Only as WinnerOnly
from heterogeneous_auctions.simulation.helpers import get_kernel
from heterogeneous_auctions.simulation.cdf_counterfactuals import recover_primitive_atoms


def smooth(query, nodes, masses, *, kernel="triweight", h=.05, grid_size=10000):
    return WinnerOnly._smooth_reverse_hazard_grid(
        np.asarray(query), np.asarray(nodes), np.asarray(masses), h,
        get_kernel(kernel), 5. if kernel == "normal" else 1., grid_size)


@pytest.mark.parametrize("kernel", ["triweight", "uniform"])
def test_empty_original_kernel_windows_have_exactly_zero_density(kernel):
    nodes = np.array([0., .01, .5, .51, .52, 1., 1.01])
    masses = np.array([1., 1., 0., 0., 0., 1., 1.]) / 7
    result = smooth(nodes, nodes, masses, kernel=kernel)
    np.testing.assert_array_equal(result[2:5], 0.)
    assert np.all(result[[0, 1, 5, 6]] > 0)


@pytest.mark.parametrize("counts", [(1, 1), (1, 3), (3, 1)])
def test_singleton_type_cannot_receive_finite_atoms_from_fft_noise(counts):
    bids = np.array([0., .01, .5, .51, .52, 1., 1.01])
    groups = np.array([2, 2, 1, 1, 1, 2, 2])
    singleton = 1 if counts[0] == 1 else 2
    if singleton == 2:
        groups = 3 - groups
    fits = [WinnerOnly().fit((bids, groups), I=sum(counts), n1=counts[0], n2=counts[1],
                            h_r=.05, grid_size=11, v_grid_min=0., v_grid_max=2., exact_smoothing=exact)
            for exact in [False, True]]
    for fit in fits:
        values = getattr(fit, f"v{singleton}_nodes")
        assert np.isposinf(values[2:5]).all()
    left, right = [recover_primitive_atoms(f.primitive_cdf_by_type[singleton]) for f in fits]
    np.testing.assert_array_equal(left[0], right[0])
    np.testing.assert_allclose(left[1], right[1], rtol=0., atol=0.)


@pytest.mark.parametrize("kernel", ["triweight", "uniform"])
def test_nonempty_windows_retain_legitimate_density_far_below_machine_epsilon(kernel):
    nodes = np.array([0., .5, 1.])
    masses = np.array([0., 1e-30, 0.])
    actual = smooth([.5], nodes, masses, kernel=kernel, h=.1, grid_size=10001)[0]
    expected = get_kernel(kernel)(np.array([0.]))[0] * 1e-30 / .1
    assert 0 < actual < np.finfo(float).eps
    assert actual == pytest.approx(expected, rel=1e-12, abs=0.)


def test_support_guard_uses_original_nodes_not_their_rounded_grid_positions():
    # The source at .49 is rounded onto .5; interpolation leaks its density to .595,
    # but .595 lies outside its actual radius-.1 support.
    result = smooth([.595], [0., .49, 1.], [0., 1., 0.], h=.1, grid_size=11)
    np.testing.assert_array_equal(result, 0.)


def test_triweight_and_uniform_have_different_endpoint_support():
    args = ([.375, .625], [0., .5, 1.], [0., 1., 0.])
    np.testing.assert_array_equal(smooth(*args, h=.125, grid_size=9), 0.)
    assert np.all(smooth(*args, kernel="uniform", h=.125, grid_size=9) > 0)


def test_gaussian_effective_radius_is_not_treated_as_exact_compact_support():
    # A query 4.9 bandwidths from the active node still has positive Gaussian mass.
    result = smooth([.49], [0., .5, 1.], [1., 0., 0.], kernel="normal", h=.1, grid_size=10001)
    expected = get_kernel("normal")(np.array([4.9])) / .1
    np.testing.assert_allclose(result, expected, rtol=1e-9, atol=0.)


@pytest.mark.parametrize("counts", [(3, 2), (5, 0)])
def test_paper_counts_retain_positive_mass_nodes_and_match_exact_support(counts):
    bids = np.array([0., .01, .5, .51, .52, 1., 1.01])
    groups = np.array([2, 2, 1, 1, 1, 2, 2]) if counts[1] else np.ones(7, dtype=int)
    fits = [WinnerOnly().fit((bids, groups), I=sum(counts), n1=counts[0], n2=counts[1],
                            h_r=.05, grid_size=11, v_grid_min=0., v_grid_max=2., exact_smoothing=exact)
            for exact in [False, True]]
    for fit in fits:
        assert np.isfinite(fit.v1_nodes[2:5]).all()
    np.testing.assert_allclose(fits[0].v1_nodes[2:5], fits[1].v1_nodes[2:5], rtol=2e-6)
