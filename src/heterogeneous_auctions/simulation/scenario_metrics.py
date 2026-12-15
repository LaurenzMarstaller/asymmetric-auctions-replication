from __future__ import annotations

"""Scenario-level metric and table builders used by `scenario_runner`."""

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid


COUNTERFACTUAL_MODES = ("normalize", "pessimistic", "optimistic")
COUNTERFACTUAL_TARGETS = (
    "baseline", "spa", "add_type1", "add_type2", "spa_add_type1", "spa_add_type2",
)
COUNTERFACTUAL_REVENUE_SPECS = (
    ("switch_to_spa", "rev_spa_hat", "rev_spa_true"),
    ("add_one_type1", "rev_fpa_cf_add_t1_hat", "rev_fpa_cf_add_t1_true"),
    ("add_one_type2", "rev_fpa_cf_add_t2_hat", "rev_fpa_cf_add_t2_true"),
    ("spa_add_one_type1", "rev_spa_cf_add_t1_hat", "rev_spa_cf_add_t1_true"),
    ("spa_add_one_type2", "rev_spa_cf_add_t2_hat", "rev_spa_cf_add_t2_true"),
)
BASELINE_REVENUE_SPECS = (
    ("baseline_fpa_structural", "rev_fpa_structural", "rev_fpa_true"),
    ("baseline_fpa_observed", "rev_fpa_observed", "rev_fpa_true"),
)


def counterfactual_environment(mechanism: str, n1=np.nan, n2=np.nan) -> dict:
    """Identify auction format and participation without changing legacy IDs."""
    composition = "baseline"
    if mechanism in {"add_one_type1", "spa_add_one_type1"}:
        composition = "add_type1"
    elif mechanism in {"add_one_type2", "spa_add_one_type2"}:
        composition = "add_type2"
    return {
        "auction_format": "SPA" if mechanism.startswith(("switch_to_spa", "spa_")) else "FPA",
        "composition": composition,
        "counterfactual_n1": n1 + int(composition == "add_type1"),
        "counterfactual_n2": n2 + int(composition == "add_type2"),
    }


COUNTERFACTUAL_ENVIRONMENT_COLUMNS = [
    "auction_format", "composition", "counterfactual_n1", "counterfactual_n2",
]

SCENARIO_COLUMNS = [
    "scenario_id",
    "setting",
    "is_heterogeneous",
    "winner_only",
    "n1",
    "n2",
    "total_bidders",
    "L",
    "bandwidth_scalar",
]
TRIM_COLUMNS = [
    "median_trim_pseudo_low_raw",
    "median_trim_pseudo_high_raw",
    "median_trim_pseudo_low_padded",
    "median_trim_pseudo_high_padded",
]
SUMMARY_COLUMNS = [
    "scenario_id",
    "setting",
    "is_heterogeneous",
    "winner_only",
    "type_label",
    "L",
    "n1",
    "n2",
    "total_bidders",
    "cdf_family_type1",
    "cdf_family_type2",
    "n_sims",
    "seed_start",
    "seed_end",
    "returned_grid_size",
    "bandwidth_scalar",
    *TRIM_COLUMNS,
    "counterfactual_spa_from_recovered_density",
    "empirical_avg_winning_bid_mean",
    "empirical_avg_winning_bid_variance",
    "empirical_type1_win_share_mean",
    "empirical_type1_win_share_variance",
    "mean_variance",
    "mean_bias",
    "mean_abs_bias",
    "mean_mse",
    "integrated_mse",
    "weighted_mean_variance",
    "weighted_mean_bias",
    "weighted_mean_abs_bias",
    "weighted_mean_mse",
]
POINTWISE_COLUMNS = [
    "scenario_id",
    "type_label",
    "L",
    "bandwidth_scalar",
    "returned_grid_size",
    "pseudo_value",
    "true_density",
    "bias",
    "variance",
    "mse",
    *TRIM_COLUMNS,
]
DENSITY_COLUMNS = [
    "scenario_id",
    "type_label",
    "L",
    "bandwidth_scalar",
    "returned_grid_size",
    "pseudo_value",
    "density_p5",
    "density_median",
    "density_mean",
    "density_p95",
    "true_density",
    *TRIM_COLUMNS,
]


COUNTERFACTUAL_REVENUE_COLUMNS = [
    *SCENARIO_COLUMNS,
    "n_sims",
    "seed_start",
    "seed_end",
    "mechanism",
    "mass_completion",
    *COUNTERFACTUAL_ENVIRONMENT_COLUMNS,
    "estimated_metric",
    "estimated_mean",
    "estimated_variance",
    "estimated_n",
    "attempted_n",
    "failed_n",
    "valid_share",
    "estimated_p5",
    "estimated_p95",
    "true_metric",
    "true_value",
    "reference_kind",
    "oracle_metric",
    "oracle_value",
    "theoretical_revenue_error",
]
COUNTERFACTUAL_ESTIMATE_COLUMNS = [
    *SCENARIO_COLUMNS,
    "seed",
    "mechanism",
    "mass_completion",
    *COUNTERFACTUAL_ENVIRONMENT_COLUMNS,
    "estimated_metric",
    "estimated_revenue",
    "estimate_status",
    "target_error",
    "counterfactual_error",
]
COUNTERFACTUAL_SOLVER_COLUMNS = [
    *SCENARIO_COLUMNS,
    "n_sims",
    "seed_start",
    "seed_end",
    "bidder_type",
    "mass_completion",
    "diagnostic",
    *COUNTERFACTUAL_ENVIRONMENT_COLUMNS,
    "success_count",
    "attempt_count",
    "preparation_failure_count",
    "success_percentage",
]


def counterfactual_estimate_table(counterfactual_runs: pd.DataFrame, context: dict) -> pd.DataFrame:
    """Convert the wide seed-level counterfactual results into a plot-ready table."""
    baseline_specs = [
        (mechanism, source)
        for mechanism, source, _ in BASELINE_REVENUE_SPECS
        if source in counterfactual_runs.columns
    ]
    counterfactual_specs = [
        (mode, mechanism, f"{source}_{mode}")
        for mode in COUNTERFACTUAL_MODES
        for mechanism, source, _ in COUNTERFACTUAL_REVENUE_SPECS
        if f"{source}_{mode}" in counterfactual_runs.columns
    ]
    records: list[dict] = []

    def target_fields(row: dict, metric: str) -> dict:
        value = row.get(metric, np.nan)
        value = np.nan if value is None else float(value)
        finite = np.isfinite(value)
        status = row.get(f"{metric}_status")
        status = str(status) if pd.notna(status) else ("ok" if finite else "failed")
        error = row.get(f"{metric}_error")
        if status == "ok" and not finite:
            status, error = "failed", "Nonfinite counterfactual revenue."
        if pd.isna(error):
            error = "" if status == "ok" else str(row.get("counterfactual_error", ""))
        return {
            "estimated_revenue": value if status == "ok" else np.nan,
            "estimate_status": status,
            "target_error": str(error),
        }

    for row in counterfactual_runs.to_dict("records"):
        common = {
            **{key: context[key] for key in SCENARIO_COLUMNS},
            "seed": int(row["seed"]),
            "counterfactual_error": str(row.get("counterfactual_error", "")),
        }
        for mechanism, source in baseline_specs:
            records.append(
                {
                    **common,
                    "mechanism": mechanism,
                    "mass_completion": (
                        "normalize" if mechanism == "baseline_fpa_structural"
                        and row.get("shared_normalized_primitives") is True else "not_applicable"
                    ),
                    **counterfactual_environment(mechanism, context["n1"], context["n2"]),
                    "estimated_metric": source,
                    **target_fields(row, source),
                }
            )
        for mode, mechanism, metric in counterfactual_specs:
            records.append(
                {
                    **common,
                    "mechanism": mechanism,
                    "mass_completion": mode,
                    **counterfactual_environment(mechanism, context["n1"], context["n2"]),
                    "estimated_metric": metric,
                    **target_fields(row, metric),
                }
            )
    return pd.DataFrame(records).reindex(columns=COUNTERFACTUAL_ESTIMATE_COLUMNS)


def scenario_metric_records(
    sim_out: dict,
    scenario_id: str,
    l_value: int,
    bandwidth_scalar: float,
    scenario_meta: dict | None = None,
) -> list[dict]:
    x = np.asarray(sim_out["x"], dtype=float)
    meta = dict(scenario_meta or {})
    base_cols = {
        "scenario_id": scenario_id,
        "L": int(l_value),
        "bandwidth_scalar": float(bandwidth_scalar),
        "setting": meta.get("setting", scenario_id),
        "is_heterogeneous": bool(meta.get("is_heterogeneous", False)),
        "winner_only": bool(meta.get("winner_only", False)),
        "n1": int(meta.get("n1", 0)),
        "n2": int(meta.get("n2", 0)),
        "total_bidders": int(meta.get("total_bidders", 0)),
        "cdf_family_type1": meta.get("cdf_family_type1", np.nan),
        "cdf_family_type2": meta.get("cdf_family_type2", np.nan),
        "n_sims": int(meta.get("n_sims", 0)),
        "seed_start": int(meta.get("seed_start", 0)),
        "seed_end": int(meta.get("seed_end", 0)),
        "returned_grid_size": int(x.size),
        "empirical_avg_winning_bid_mean": float(sim_out.get("empirical_avg_winning_bid_mean", np.nan)),
        "empirical_avg_winning_bid_variance": float(sim_out.get("empirical_avg_winning_bid_variance", np.nan)),
        "empirical_type1_win_share_mean": float(sim_out.get("empirical_type1_win_share_mean", np.nan)),
        "empirical_type1_win_share_variance": float(
            sim_out.get("empirical_type1_win_share_variance", np.nan)
        ),
    }

    base_cols["counterfactual_spa_from_recovered_density"] = float(
        _spa_from_recovered_density(
            sim_out,
            is_heterogeneous=bool(meta.get("is_heterogeneous", False)),
            n1=int(meta.get("n1", 0)),
            n2=int(meta.get("n2", 0)),
            total_bidders=int(meta.get("total_bidders", 0)),
        )
    )
    records: list[dict] = []
    if "pointwise_variance_by_type" in sim_out:
        for type_id, variance_grid in sorted(sim_out["pointwise_variance_by_type"].items()):
            variance_arr = np.asarray(variance_grid, dtype=float)
            bias_grid = sim_out.get("pointwise_bias_by_type", {}).get(type_id)
            mse_grid = sim_out.get("pointwise_mse_by_type", {}).get(type_id)
            bias_arr = np.asarray(bias_grid, dtype=float) if bias_grid is not None else np.full_like(variance_arr, np.nan)
            mse_arr = np.asarray(mse_grid, dtype=float) if mse_grid is not None else np.full_like(variance_arr, np.nan)
            true_grid = _select_true_grid(sim_out, type_id=type_id)
            records.append(
                {
                    **base_cols,
                    **_trim_scalar_snapshot(sim_out, type_id=type_id),
                    "type_label": f"type_{type_id}",
                    "mean_variance": float(np.nanmean(variance_arr)),
                    "mean_bias": float(np.nanmean(bias_arr)),
                    "mean_abs_bias": float(np.nanmean(np.abs(bias_arr))),
                    "mean_mse": float(np.nanmean(mse_arr)),
                    "weighted_mean_variance": _weighted_average_over_true_density(x, variance_arr, true_grid),
                    "weighted_mean_bias": _weighted_average_over_true_density(x, bias_arr, true_grid),
                    "weighted_mean_abs_bias": _weighted_average_over_true_density(x, np.abs(bias_arr), true_grid),
                    "weighted_mean_mse": _weighted_average_over_true_density(x, mse_arr, true_grid),
                    **_full_support_metric_snapshot(sim_out, type_id=type_id),
                }
            )
        return records

    variance_grid = sim_out.get("pointwise_variance")
    if variance_grid is None:
        raise ValueError("Simulation output is missing pointwise variance metrics.")
    variance_arr = np.asarray(variance_grid, dtype=float)
    bias_grid = sim_out.get("pointwise_bias")
    mse_grid = sim_out.get("pointwise_mse")
    bias_arr = np.asarray(bias_grid, dtype=float) if bias_grid is not None else np.full_like(variance_arr, np.nan)
    mse_arr = np.asarray(mse_grid, dtype=float) if mse_grid is not None else np.full_like(variance_arr, np.nan)
    true_grid = _select_true_grid(sim_out, type_id=None)
    records.append(
        {
            **base_cols,
            **_trim_scalar_snapshot(sim_out, type_id=None),
            "type_label": "overall",
            "mean_variance": float(np.nanmean(variance_arr)),
            "mean_bias": float(np.nanmean(bias_arr)),
            "mean_abs_bias": float(np.nanmean(np.abs(bias_arr))),
            "mean_mse": float(np.nanmean(mse_arr)),
            "weighted_mean_variance": _weighted_average_over_true_density(x, variance_arr, true_grid),
            "weighted_mean_bias": _weighted_average_over_true_density(x, bias_arr, true_grid),
            "weighted_mean_abs_bias": _weighted_average_over_true_density(x, np.abs(bias_arr), true_grid),
            "weighted_mean_mse": _weighted_average_over_true_density(x, mse_arr, true_grid),
            **_full_support_metric_snapshot(sim_out),
        }
    )
    return records


def scenario_pointwise_frames(
    sim_out: dict,
    scenario_id: str,
    l_value: int,
    bandwidth_scalar: float,
) -> list[pd.DataFrame]:
    x = np.asarray(sim_out["x"], dtype=float)
    frames: list[pd.DataFrame] = []

    if "pointwise_variance_by_type" in sim_out:
        for type_id, variance_grid in sorted(sim_out["pointwise_variance_by_type"].items()):
            frames.append(
                _build_pointwise_frame(
                    scenario_id=scenario_id,
                    type_label=f"type_{type_id}",
                    l_value=l_value,
                    bandwidth_scalar=bandwidth_scalar,
                    trim_snapshot=_trim_scalar_snapshot(sim_out, type_id=type_id),
                    x=x,
                    variance_grid=np.asarray(variance_grid, dtype=float),
                    bias_grid=sim_out.get("pointwise_bias_by_type", {}).get(type_id),
                    mse_grid=sim_out.get("pointwise_mse_by_type", {}).get(type_id),
                    true_density_grid=_select_true_grid(sim_out, type_id=type_id),
                )
            )
        return frames

    variance_grid = sim_out.get("pointwise_variance")
    if variance_grid is None:
        raise ValueError("Simulation output is missing pointwise variance metrics.")
    frames.append(
        _build_pointwise_frame(
            scenario_id=scenario_id,
            type_label="overall",
            l_value=l_value,
            bandwidth_scalar=bandwidth_scalar,
            trim_snapshot=_trim_scalar_snapshot(sim_out, type_id=None),
            x=x,
            variance_grid=np.asarray(variance_grid, dtype=float),
            bias_grid=sim_out.get("pointwise_bias"),
            mse_grid=sim_out.get("pointwise_mse"),
            true_density_grid=_select_true_grid(sim_out, type_id=None),
        )
    )
    return frames


def scenario_density_frames(
    sim_out: dict,
    scenario_id: str,
    l_value: int,
    bandwidth_scalar: float,
) -> list[pd.DataFrame]:
    x = np.asarray(sim_out["x"], dtype=float)
    frames: list[pd.DataFrame] = []
    if "curves_by_type" in sim_out:
        for type_id, curves in sorted(sim_out["curves_by_type"].items()):
            frames.append(
                _build_density_frame(
                    scenario_id=scenario_id,
                    type_label=f"type_{type_id}",
                    l_value=l_value,
                    bandwidth_scalar=bandwidth_scalar,
                    trim_snapshot=_trim_scalar_snapshot(sim_out, type_id=type_id),
                    x=x,
                    curves=curves,
                    true_density_grid=_select_true_grid(sim_out, type_id=type_id),
                )
            )
        return frames

    frames.append(
        _build_density_frame(
            scenario_id=scenario_id,
            type_label="overall",
            l_value=l_value,
            bandwidth_scalar=bandwidth_scalar,
            trim_snapshot=_trim_scalar_snapshot(sim_out, type_id=None),
            x=x,
            curves=sim_out["curves"],
            true_density_grid=_select_true_grid(sim_out, type_id=None),
        )
    )
    return frames


def _trim_scalar_snapshot(sim_out: dict, type_id: int | None = None) -> dict[str, float]:
    out = {
        "median_trim_pseudo_low_raw": np.nan,
        "median_trim_pseudo_high_raw": np.nan,
        "median_trim_pseudo_low_padded": np.nan,
        "median_trim_pseudo_high_padded": np.nan,
    }

    if type_id is None:
        for key in out:
            value = sim_out.get(key, np.nan)
            try:
                out[key] = float(value)
            except (TypeError, ValueError):
                out[key] = np.nan
        return out

    bounds_raw = sim_out.get("median_trim_pseudo_bounds_raw_by_type", {})
    bounds_padded = sim_out.get("median_trim_pseudo_bounds_padded_by_type", {})
    raw = bounds_raw.get(type_id, bounds_raw.get(str(type_id)))
    padded = bounds_padded.get(type_id, bounds_padded.get(str(type_id)))
    if raw is not None and len(raw) == 2:
        try:
            out["median_trim_pseudo_low_raw"] = float(raw[0])
            out["median_trim_pseudo_high_raw"] = float(raw[1])
        except (TypeError, ValueError):
            pass
    if padded is not None and len(padded) == 2:
        try:
            out["median_trim_pseudo_low_padded"] = float(padded[0])
            out["median_trim_pseudo_high_padded"] = float(padded[1])
        except (TypeError, ValueError):
            pass
    return out


def _normalize_density_grid(x: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, float]:
    x_arr = np.asarray(x, dtype=float).reshape(-1)
    f_arr = np.asarray(f, dtype=float).reshape(-1)
    if x_arr.shape != f_arr.shape:
        raise ValueError("x and f must have matching shape.")
    f_raw = np.where(np.isfinite(f_arr), f_arr, 0.0)
    if np.any(f_raw < -1e-12):
        raise ValueError("Density has negative values.")
    f_nonneg = np.clip(f_raw, 0.0, None)
    mass = float(trapezoid(f_nonneg, x_arr))
    if not np.isfinite(mass):
        raise ValueError("Density mass is not finite.")
    if mass < 0.0:
        raise ValueError("Density has negative mass.")
    if mass == 0.0:
        return np.zeros_like(f_nonneg), 0.0
    return f_nonneg / mass, mass


def _cdf_from_density_grid(x: np.ndarray, f_norm: np.ndarray) -> np.ndarray:
    x_arr = np.asarray(x, dtype=float).reshape(-1)
    f_arr = np.asarray(f_norm, dtype=float).reshape(-1)
    increments = 0.5 * (f_arr[:-1] + f_arr[1:]) * np.diff(x_arr)
    F = np.concatenate(([0.0], np.cumsum(increments)))
    total = float(F[-1])
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("Cannot build CDF from density.")
    F = F / total
    F = np.maximum.accumulate(np.clip(F, 0.0, 1.0))
    F[-1] = 1.0
    return F


def _spa_from_recovered_density(
    sim_out: dict,
    *,
    is_heterogeneous: bool,
    n1: int,
    n2: int,
    total_bidders: int,
) -> float:
    x = np.asarray(sim_out["x"], dtype=float)
    if x.size < 2:
        return np.nan
    if is_heterogeneous:
        curves_by_type = sim_out.get("curves_by_type", {})
        f1_mean = np.asarray(curves_by_type.get(1, {}).get("mean"), dtype=float)
        f2_mean = np.asarray(curves_by_type.get(2, {}).get("mean"), dtype=float)
        if f1_mean.shape != x.shape or f2_mean.shape != x.shape:
            return np.nan
        f1_norm, mass1 = _normalize_density_grid(x, f1_mean)
        f2_norm, mass2 = _normalize_density_grid(x, f2_mean)
        if mass1 == 0.0 or mass2 == 0.0:
            return 0.0
        F1 = _cdf_from_density_grid(x, f1_norm)
        F2 = _cdf_from_density_grid(x, f2_norm)
        FS = (
            (F1**n1) * (F2**n2)
            + n1 * (1.0 - F1) * (F1 ** (n1 - 1)) * (F2**n2)
            + n2 * (1.0 - F2) * (F2 ** (n2 - 1)) * (F1**n1)
        )
        FS = np.maximum.accumulate(np.clip(FS, 0.0, 1.0))
        FS[-1] = 1.0
        return float(x[0] + trapezoid(np.clip(1.0 - FS, 0.0, None), x))

    curves = sim_out.get("curves", {})
    f_mean = np.asarray(curves.get("mean"), dtype=float)
    if f_mean.shape != x.shape:
        return np.nan
    f_norm, mass = _normalize_density_grid(x, f_mean)
    if mass == 0.0:
        return 0.0
    F = _cdf_from_density_grid(x, f_norm)
    I = max(int(total_bidders), 2)
    FS = (F**I) + I * (1.0 - F) * (F ** (I - 1))
    FS = np.maximum.accumulate(np.clip(FS, 0.0, 1.0))
    FS[-1] = 1.0
    return float(x[0] + trapezoid(np.clip(1.0 - FS, 0.0, None), x))


def full_support_density_error_metrics(
    x: np.ndarray,
    y_values: np.ndarray,
    true_density_fn,
    value_support: tuple[float, float],
) -> dict:
    """Integrate density errors over the complete true valuation support.

    The estimated curves are interpolated to the exact support endpoints and
    the true PDF is evaluated there directly. This avoids extending the
    integral onto a padded plotting grid or interpolating the true PDF across
    its discontinuity at a truncation boundary. Trimmed tails remain part of
    the loss. ``integrated_mse`` is Monte Carlo mean integrated squared error
    (MISE). Unweighted mean summaries divide support integrals by its length;
    weighted summaries normalize by the numerical integral of the true density.
    """
    x_arr = np.asarray(x, dtype=float).reshape(-1)
    y_arr = np.asarray(y_values, dtype=float)
    support = np.asarray(value_support, dtype=float)
    if support.shape != (2,) or not np.all(np.isfinite(support)) or support[0] >= support[1]:
        raise ValueError("value_support must contain finite, increasing bounds.")
    if x_arr.size < 2 or not np.all(np.isfinite(x_arr)) or np.any(np.diff(x_arr) <= 0):
        raise ValueError("The density grid must be finite and strictly increasing.")
    if y_arr.ndim != 2 or y_arr.shape[0] == 0 or y_arr.shape[1] != x_arr.size:
        raise ValueError("y_values must have shape (n_sims, n_grid) with at least one simulation.")
    lower, upper = map(float, support)
    if x_arr[0] > lower or x_arr[-1] < upper:
        raise ValueError("The density grid must cover the complete true valuation support.")

    integration_grid = np.concatenate(([lower], x_arr[(x_arr > lower) & (x_arr < upper)], [upper]))
    estimates = np.vstack([np.interp(integration_grid, x_arr, curve) for curve in y_arr])
    truth = np.asarray(true_density_fn(integration_grid), dtype=float)
    if truth.shape != integration_grid.shape or not np.all(np.isfinite(truth)) or np.any(truth < 0):
        raise ValueError("true_density_fn must return a finite nonnegative density on the support.")
    if not np.all(np.isfinite(estimates)):
        raise ValueError("Estimated densities must be finite over the complete true support.")
    errors = estimates - truth[None, :]
    squared_errors = errors**2
    integrated_errors = trapezoid(squared_errors, integration_grid, axis=1)
    bias = np.mean(errors, axis=0)
    variance = np.var(estimates, axis=0)
    mse = np.mean(squared_errors, axis=0)
    mass = float(trapezoid(truth, integration_grid))
    if mass <= 0:
        raise ValueError("The true density must have positive mass on its support.")

    def weighted_mean(values: np.ndarray) -> float:
        return float(trapezoid(values * truth, integration_grid) / mass)

    width = upper - lower
    integrated_mse = float(np.mean(integrated_errors))
    return {
        "integrated_mse": integrated_mse,
        "integrated_squared_errors_by_sim": integrated_errors,
        "mean_mse": integrated_mse / width,
        "mean_variance": float(trapezoid(variance, integration_grid) / width),
        "mean_bias": float(trapezoid(bias, integration_grid) / width),
        "mean_abs_bias": float(trapezoid(np.abs(bias), integration_grid) / width),
        "weighted_mean_variance": weighted_mean(variance),
        "weighted_mean_bias": weighted_mean(bias),
        "weighted_mean_abs_bias": weighted_mean(np.abs(bias)),
        "weighted_mean_mse": weighted_mean(mse),
    }


def _full_support_metric_snapshot(sim_out: dict, type_id: int | None = None) -> dict:
    """Use exact-support summaries when present; keep older saved fits readable."""
    if type_id is None:
        metrics = sim_out.get("full_support_metrics", {})
    else:
        metrics = sim_out.get("full_support_metrics_by_type", {}).get(type_id, {})
    out = {"integrated_mse": float(metrics.get("integrated_mse", np.nan))}
    for name in (
        "mean_variance", "mean_bias", "mean_abs_bias", "mean_mse",
        "weighted_mean_variance", "weighted_mean_bias", "weighted_mean_abs_bias", "weighted_mean_mse",
    ):
        if name in metrics:
            out[name] = float(metrics[name])
    return out


def _weighted_average_over_true_density(
    x: np.ndarray,
    metric_values: np.ndarray,
    true_density_values: np.ndarray | None,
) -> float:
    if true_density_values is None:
        return np.nan
    x_arr = np.asarray(x, dtype=float).reshape(-1)
    m_arr = np.asarray(metric_values, dtype=float).reshape(-1)
    w_arr = np.asarray(true_density_values, dtype=float).reshape(-1)
    if x_arr.shape != m_arr.shape or x_arr.shape != w_arr.shape:
        raise ValueError("x, metric_values, and true_density_values must share shape.")
    mask = np.isfinite(x_arr) & np.isfinite(m_arr) & np.isfinite(w_arr) & (w_arr >= 0)
    if int(np.sum(mask)) < 2:
        return np.nan
    x_use = x_arr[mask]
    order = np.argsort(x_use)
    x_sorted = x_use[order]
    m_sorted = m_arr[mask][order]
    w_sorted = w_arr[mask][order]
    denom = float(trapezoid(w_sorted, x_sorted))
    if not np.isfinite(denom) or denom <= 0:
        return np.nan
    numer = float(trapezoid(m_sorted * w_sorted, x_sorted))
    return numer / denom


def _select_true_grid(sim_out: dict, type_id: int | None = None) -> np.ndarray | None:
    if type_id is None:
        grid = sim_out.get("true_density_grid")
        return None if grid is None else np.asarray(grid, dtype=float)
    grid = sim_out.get("true_density_grid_by_type", {}).get(type_id)
    return None if grid is None else np.asarray(grid, dtype=float)


def _build_pointwise_frame(
    *,
    scenario_id: str,
    type_label: str,
    l_value: int,
    bandwidth_scalar: float,
    trim_snapshot: dict[str, float],
    x: np.ndarray,
    variance_grid: np.ndarray,
    bias_grid: np.ndarray | None,
    mse_grid: np.ndarray | None,
    true_density_grid: np.ndarray | None,
) -> pd.DataFrame:
    x_arr = np.asarray(x, dtype=float)
    var_arr = np.asarray(variance_grid, dtype=float)
    if var_arr.shape != x_arr.shape:
        raise ValueError("Pointwise variance grid shape does not match x grid.")

    if bias_grid is None:
        bias_arr = np.full_like(x_arr, np.nan, dtype=float)
    else:
        bias_arr = np.asarray(bias_grid, dtype=float)
        if bias_arr.shape != x_arr.shape:
            raise ValueError("Pointwise bias grid shape does not match x grid.")

    if mse_grid is None:
        mse_arr = np.full_like(x_arr, np.nan, dtype=float)
    else:
        mse_arr = np.asarray(mse_grid, dtype=float)
        if mse_arr.shape != x_arr.shape:
            raise ValueError("Pointwise MSE grid shape does not match x grid.")

    if true_density_grid is None:
        true_arr = np.full_like(x_arr, np.nan, dtype=float)
    else:
        true_arr = np.asarray(true_density_grid, dtype=float)
        if true_arr.shape != x_arr.shape:
            raise ValueError("True-density grid shape does not match x grid.")

    return pd.DataFrame(
        {
            "scenario_id": scenario_id,
            "type_label": type_label,
            "L": int(l_value),
            "bandwidth_scalar": float(bandwidth_scalar),
            "returned_grid_size": int(x_arr.size),
            "pseudo_value": x_arr,
            "true_density": true_arr,
            "bias": bias_arr,
            "variance": var_arr,
            "mse": mse_arr,
            "median_trim_pseudo_low_raw": float(trim_snapshot.get("median_trim_pseudo_low_raw", np.nan)),
            "median_trim_pseudo_high_raw": float(trim_snapshot.get("median_trim_pseudo_high_raw", np.nan)),
            "median_trim_pseudo_low_padded": float(trim_snapshot.get("median_trim_pseudo_low_padded", np.nan)),
            "median_trim_pseudo_high_padded": float(trim_snapshot.get("median_trim_pseudo_high_padded", np.nan)),
        }
    )


def _build_density_frame(
    *,
    scenario_id: str,
    type_label: str,
    l_value: int,
    bandwidth_scalar: float,
    trim_snapshot: dict[str, float],
    x: np.ndarray,
    curves: dict,
    true_density_grid: np.ndarray | None,
) -> pd.DataFrame:
    x_arr = np.asarray(x, dtype=float)
    median = np.asarray(curves.get("p50", curves.get("median")), dtype=float)
    mean = curves.get("mean")
    p5 = curves.get("p5")
    p95 = curves.get("p95")
    if mean is None:
        mean_arr = np.full_like(median, np.nan, dtype=float)
    else:
        mean_arr = np.asarray(mean, dtype=float)
    if p5 is None:
        p5_arr = np.full_like(median, np.nan, dtype=float)
    else:
        p5_arr = np.asarray(p5, dtype=float)
    if p95 is None:
        p95_arr = np.full_like(median, np.nan, dtype=float)
    else:
        p95_arr = np.asarray(p95, dtype=float)
    if true_density_grid is None:
        true_arr = np.full_like(median, np.nan, dtype=float)
    else:
        true_arr = np.asarray(true_density_grid, dtype=float)

    return pd.DataFrame(
        {
            "scenario_id": scenario_id,
            "type_label": type_label,
            "L": int(l_value),
            "bandwidth_scalar": float(bandwidth_scalar),
            "returned_grid_size": int(x_arr.size),
            "pseudo_value": x_arr,
            "density_p5": p5_arr,
            "density_median": median,
            "density_mean": mean_arr,
            "density_p95": p95_arr,
            "true_density": true_arr,
            "median_trim_pseudo_low_raw": float(trim_snapshot.get("median_trim_pseudo_low_raw", np.nan)),
            "median_trim_pseudo_high_raw": float(trim_snapshot.get("median_trim_pseudo_high_raw", np.nan)),
            "median_trim_pseudo_low_padded": float(trim_snapshot.get("median_trim_pseudo_low_padded", np.nan)),
            "median_trim_pseudo_high_padded": float(trim_snapshot.get("median_trim_pseudo_high_padded", np.nan)),
        }
    )
