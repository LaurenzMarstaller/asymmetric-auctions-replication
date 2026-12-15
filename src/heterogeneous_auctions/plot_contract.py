"""Versioned study-wide axis limits for every simulation diagnostic."""

from __future__ import annotations


PLOT_AXIS_CONTRACT_VERSION = "2026-08-v2"
PLOT_AXIS_CONTRACT = {
    "density_x": (0.05, 2.6),
    "density_y": (0.0, 2.0),
    "pointwise_x": (0.05, 2.5),
    "pointwise_mse_y": (0.0, 0.75),
    "pointwise_bias_y": (-0.9, 0.9),
    "pointwise_variance_y": (0.0, 0.75),
    "bandwidth_x": (0.2, 5.0),
    "weighted_mse_y": (0.0, 0.45),
    "weighted_bias_y": (-0.5, 0.5),
    "weighted_variance_y": (0.0, 0.25),
    "counterfactual_sample_size_x": (0.0, 26_250.0),
    "counterfactual_revenue_y": (0.0, 2.5),
}
