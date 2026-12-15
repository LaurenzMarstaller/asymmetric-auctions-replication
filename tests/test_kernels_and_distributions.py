import numpy as np

from heterogeneous_auctions.simulation.asymmetric_fpa_bidding import solve_fpa_two_groups
from heterogeneous_auctions.simulation.dgp import GPV_DGP
from heterogeneous_auctions.simulation.distributions import UniformValueDistribution, build_value_distribution
from heterogeneous_auctions.simulation.estimators import GPV_Estimator
from heterogeneous_auctions.simulation.helpers import get_kernel_spec, weighted_kde


def test_compact_weighted_kde_matches_full_sum_with_absolute_weights():
    rng = np.random.default_rng(192)
    nodes = rng.uniform(-2, 3, 5000)
    weights = rng.uniform(0, 1, nodes.size)
    weights *= 0.63 / weights.sum()
    grid = np.r_[rng.uniform(-3, 4, 101), -10, 10]
    for name in ("triweight", "uniform", "normal"):
        kernel = get_kernel_spec(name)["func"]
        for h in (0.01, 0.2, 3.0):
            expected = (kernel((grid[:, None] - nodes) / h) * weights).sum(axis=1) / h
            actual = weighted_kde(grid, nodes, weights, h, kernel_func=kernel, weight_total=1.0)
            np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-15)


def test_compact_weighted_kde_keeps_support_edge_and_exterior_nodes():
    nodes = np.array([0.0, 1.0, -1.0, 2.0, -2.0])
    weights = np.array([0.1, 0.2, 0.3, 0.15, 0.25])
    grid = np.array([1.0, 0.0, -1.0])
    for name in ("triweight", "uniform"):
        kernel = get_kernel_spec(name)["func"]
        expected = (kernel(grid[:, None] - nodes) * weights).sum(axis=1)
        np.testing.assert_allclose(weighted_kde(grid, nodes, weights, 1.0, kernel_func=kernel), expected)


def test_kernel_specs_supported() -> None:
    u = np.array([-2.0, -0.5, 0.0, 0.5, 2.0])
    for kernel_name in ("triweight", "uniform", "normal", "gaussian"):
        spec = get_kernel_spec(kernel_name)
        vals = spec["func"](u)
        assert vals.shape == u.shape
        assert np.all(np.isfinite(vals))
        assert vals[2] > 0


def test_uniform_distribution_cdf_pdf_ppf() -> None:
    dist = UniformValueDistribution(a=0.2, b=2.2)
    x = np.array([0.0, 0.2, 1.2, 2.2, 3.0])
    cdf = dist.cdf(x)
    pdf = dist.pdf(x)
    assert np.allclose(cdf, np.array([0.0, 0.0, 0.5, 1.0, 1.0]))
    assert np.allclose(pdf, np.array([0.0, 0.5, 0.5, 0.5, 0.0]))
    u = np.array([0.0, 0.5, 1.0])
    assert np.allclose(dist.ppf(u), np.array([0.2, 1.2, 2.2]))


def test_gpv_dgp_accepts_uniform_distribution_family() -> None:
    dgp = GPV_DGP(a=0.2, b=2.2, distribution_family="uniform")
    bids = dgp.sample(L=6, I=4, seed=7)
    assert bids.shape == (6, 4)
    assert np.isfinite(bids.to_numpy()).all()
    assert (bids.to_numpy() >= 0.2).all()
    assert (bids.to_numpy() <= 2.2).all()


def test_asymmetric_solver_accepts_custom_cdf_pdf() -> None:
    dist1 = build_value_distribution("uniform", a=0.2, b=2.2)
    dist2 = build_value_distribution("trunc_lognormal", a=0.2, b=2.2, mu=0.0, sigma=0.6)
    bid1, bid2, out = solve_fpa_two_groups(
        n1=2,
        n2=2,
        cdf1=dist1.cdf,
        pdf1=dist1.pdf,
        cdf2=dist2.cdf,
        pdf2=dist2.pdf,
        vmin=0.2,
        vmax=2.2,
        n_grid=120,
        max_iter=80,
        tol=1e-10,
        relax=0.8,
        reference_group=2,
        verbose=False,
    )
    v_mid = 1.2
    b1 = float(bid1(v_mid))
    b2 = float(bid2(v_mid))
    assert np.isfinite(b1)
    assert np.isfinite(b2)
    assert out["iterations"] > 0


def test_homo_winner_single_observation_returns_zero_density_grid() -> None:
    est = GPV_Estimator(kernel="triweight")
    est.fit(
        bids=np.array([[0.8]]),
        I=5,
        winner_only=True,
        grid_size=60,
        b_grid_min=0.0,
        b_grid_max=3.0,
        v_grid_min=0.0,
        v_grid_max=2.6,
    )
    assert est.f_on_v_grid is not None
    assert est.f_on_v_grid.shape == (60,)
    assert np.all(np.isfinite(est.f_on_v_grid))
    assert np.allclose(est.f_on_v_grid, 0.0)


def test_bandwidth_scalar_scales_rule_of_thumb_h_g() -> None:
    bids = np.linspace(0.3, 2.3, 60).reshape(20, 3)
    est_base = GPV_Estimator(kernel="triweight").fit(
        bids=bids,
        I=3,
        grid_size=80,
        b_grid_min=0.0,
        b_grid_max=3.0,
        v_grid_min=0.0,
        v_grid_max=2.6,
        bandwidth_scalar=1.0,
    )
    est_scaled = GPV_Estimator(kernel="triweight").fit(
        bids=bids,
        I=3,
        grid_size=80,
        b_grid_min=0.0,
        b_grid_max=3.0,
        v_grid_min=0.0,
        v_grid_max=2.6,
        bandwidth_scalar=0.5,
    )
    assert est_base.h_g is not None
    assert est_scaled.h_g is not None
    assert np.isclose(est_scaled.h_g, 0.5 * est_base.h_g, rtol=1e-6, atol=0.0)


def test_bandwidth_scalar_must_be_positive() -> None:
    est = GPV_Estimator(kernel="triweight")
    bids = np.array([[0.7, 0.9, 1.2], [0.8, 1.0, 1.1]])
    try:
        est.fit(
            bids=bids,
            I=3,
            grid_size=40,
            b_grid_min=0.0,
            b_grid_max=3.0,
            v_grid_min=0.0,
            v_grid_max=2.6,
            bandwidth_scalar=0.0,
        )
    except ValueError as exc:
        assert "bandwidth_scalar" in str(exc)
    else:
        raise AssertionError("Expected ValueError for non-positive bandwidth_scalar.")
