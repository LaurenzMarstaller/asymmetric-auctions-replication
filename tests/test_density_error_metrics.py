import numpy as np
import pytest

from heterogeneous_auctions.simulation.scenario_metrics import (
    SUMMARY_COLUMNS,
    full_support_density_error_metrics,
    scenario_metric_records,
)


def test_integrated_density_error_uses_exact_true_support_not_plot_padding() -> None:
    x = np.array([-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0])
    estimates = np.zeros((1, x.size))
    estimates[0, [0, -1]] = 100.0  # Plotting-grid tails are outside the loss domain.

    def uniform_pdf(v):
        return np.where((v >= 0.25) & (v <= 1.75), 2.0 / 3.0, 0.0)

    metrics = full_support_density_error_metrics(x, estimates, uniform_pdf, (0.25, 1.75))

    # Exact endpoints are not original grid points. Evaluating the true PDF
    # there directly preserves its nonzero value at each truncation boundary.
    assert metrics["integrated_mse"] == pytest.approx(2.0 / 3.0)
    assert metrics["mean_mse"] == pytest.approx(4.0 / 9.0)
    assert metrics["mean_variance"] == pytest.approx(0.0)
    assert metrics["mean_bias"] == pytest.approx(-2.0 / 3.0)
    assert metrics["mean_abs_bias"] == pytest.approx(2.0 / 3.0)
    assert metrics["weighted_mean_mse"] == pytest.approx(4.0 / 9.0)
    assert metrics["integrated_squared_errors_by_sim"] == pytest.approx([2.0 / 3.0])


def test_full_support_error_includes_unestimated_trimmed_tails() -> None:
    x = np.linspace(0.0, 1.0, 5)
    estimates = np.array([[0.0, 1.0, 1.0, 1.0, 0.0]])
    metrics = full_support_density_error_metrics(x, estimates, np.ones_like, (0.0, 1.0))

    # The interior is recovered perfectly, but zero-density tail estimates
    # still contribute to the full-support loss.
    assert metrics["integrated_mse"] == pytest.approx(0.25)
    assert metrics["mean_mse"] == pytest.approx(0.25)
    assert metrics["mean_bias"] == pytest.approx(-0.25)
    assert metrics["mean_abs_bias"] == pytest.approx(0.25)
    assert metrics["weighted_mean_mse"] == pytest.approx(0.25)


def test_density_weighting_and_ordinary_mise_measure_different_losses() -> None:
    x = np.linspace(0.0, 1.0, 1001)
    estimates = np.vstack([np.zeros_like(x), 2.0 * x])
    metrics = full_support_density_error_metrics(x, estimates, lambda v: 2.0 * v, (0.0, 1.0))

    # One replication estimates zero everywhere; the other recovers f(v)=2v.
    # Their average ISE is 1/2 integral 4v^2 dv; density weighting instead
    # gives 1/2 integral 8v^3 dv.
    assert metrics["integrated_mse"] == pytest.approx(2.0 / 3.0, abs=1e-6)
    assert metrics["mean_variance"] == pytest.approx(1.0 / 3.0, abs=1e-6)
    assert metrics["mean_bias"] == pytest.approx(-0.5)
    assert metrics["mean_abs_bias"] == pytest.approx(0.5)
    assert metrics["weighted_mean_mse"] == pytest.approx(1.0, abs=2e-6)
    assert metrics["integrated_squared_errors_by_sim"] == pytest.approx([4.0 / 3.0, 0.0], abs=1e-6)
    assert metrics["integrated_mse"] == pytest.approx(np.mean(metrics["integrated_squared_errors_by_sim"]))


def test_ordinary_mise_keeps_regions_where_true_density_is_zero() -> None:
    x = np.linspace(0.0, 3.0, 7)

    def pdf(v):
        return np.where((v <= 1.0) | (v >= 2.0), 0.5, 0.0)

    estimates = pdf(x)[None, :]
    estimates[0, 3] = 1.0
    metrics = full_support_density_error_metrics(x, estimates, pdf, (0.0, 3.0))

    assert metrics["integrated_mse"] == pytest.approx(0.5)
    assert metrics["weighted_mean_mse"] == pytest.approx(0.0)


def test_full_support_metrics_reject_an_interior_only_grid() -> None:
    with pytest.raises(ValueError, match="complete true valuation support"):
        full_support_density_error_metrics(
            np.array([0.2, 0.8]), np.ones((1, 2)), np.ones_like, (0.0, 1.0)
        )


@pytest.mark.parametrize("two_types", [False, True])
def test_summary_exports_exact_support_mise_and_weighted_loss(two_types: bool) -> None:
    metrics = {
        "integrated_mse": 0.25,
        "mean_mse": 0.25,
        "mean_variance": 0.08,
        "mean_bias": -0.1,
        "mean_abs_bias": 0.2,
        "weighted_mean_mse": 0.5,
        "weighted_mean_variance": 0.1,
        "weighted_mean_bias": -0.2,
        "weighted_mean_abs_bias": 0.2,
    }
    sim_out = {"x": np.array([0.0, 1.0])}
    if two_types:
        sim_out.update(
            pointwise_variance_by_type={1: np.zeros(2), 2: np.zeros(2)},
            pointwise_bias_by_type={1: np.zeros(2), 2: np.zeros(2)},
            pointwise_mse_by_type={1: np.full(2, 999.0), 2: np.full(2, 999.0)},
            true_density_grid_by_type={1: np.ones(2), 2: np.ones(2)},
            full_support_metrics_by_type={1: metrics, 2: metrics},
        )
    else:
        sim_out.update(
            pointwise_variance=np.zeros(2),
            pointwise_bias=np.zeros(2),
            pointwise_mse=np.full(2, 999.0),
            true_density_grid=np.ones(2),
            full_support_metrics=metrics,
        )
    records = scenario_metric_records(sim_out, "test", 10, 1.0)

    assert "integrated_mse" in SUMMARY_COLUMNS
    assert len(records) == (2 if two_types else 1)
    for record in records:
        assert record["integrated_mse"] == 0.25
        assert record["mean_mse"] == 0.25
        assert record["mean_variance"] == 0.08
        assert record["mean_bias"] == -0.1
        assert record["mean_abs_bias"] == 0.2
        assert record["weighted_mean_mse"] == 0.5
        assert record["weighted_mean_variance"] == 0.1
        assert record["weighted_mean_bias"] == -0.2
