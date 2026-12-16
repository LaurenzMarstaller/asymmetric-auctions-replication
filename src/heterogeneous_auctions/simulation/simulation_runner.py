from __future__ import annotations


import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed

from .scenario_metrics import full_support_density_error_metrics


def _extract_empirical_winning_bid_mean(sample_out) -> float:
    if isinstance(sample_out, pd.DataFrame):
        if "winning_bid" in sample_out.columns:
            values = sample_out["winning_bid"].to_numpy(dtype=float).reshape(-1)
        else:
            arr = sample_out.to_numpy(dtype=float)
            values = np.nanmax(arr, axis=1) if arr.ndim == 2 and arr.shape[1] > 0 else arr.reshape(-1)
    else:
        arr = np.asarray(sample_out, dtype=float)
        values = np.nanmax(arr, axis=1) if arr.ndim == 2 and arr.shape[1] > 0 else arr.reshape(-1)
    finite = values[np.isfinite(values)]                                                                # creates a mask to only consider finite values
    return float(np.mean(finite)) if finite.size else np.nan


def _extract_empirical_type1_win_share(sample_out) -> float:
    if not isinstance(sample_out, pd.DataFrame) or "winner_group" not in sample_out.columns:
        return np.nan
    winner_groups = sample_out["winner_group"].to_numpy(dtype=float).reshape(-1)
    finite = winner_groups[np.isfinite(winner_groups)]
    return float(np.mean(finite == 1)) if finite.size else np.nan




def _resolve_true_density_for_type(true_density, type_index: int):
    if true_density is None:
        return None
    if isinstance(true_density, dict):
        return true_density.get(type_index)
    if callable(true_density):
        return true_density
    return None




def _compute_pointwise_density_metrics(
    x: np.ndarray,              #the grid
    y_values: np.ndarray,       # for each simulation, the estimated density values at each grid point
    true_density_fn=None,
) -> dict:
    y = np.asarray(y_values, dtype=float)
    if y.ndim != 2:
        raise ValueError("y_values must have shape (n_sims, n_grid).")


    out = {
        "pointwise_variance": np.nanvar(y, axis=0),         #variance at each grid point across simulations
    }


    if callable(true_density_fn):                           # if true_density_fn is provided, compute bias and MSE
        true_grid = np.asarray(true_density_fn(x), dtype=float)
        if true_grid.shape != x.shape:
            raise ValueError("true_density(x) must return an array matching x shape.")
        mean_grid = np.nanmean(y, axis=0)
        bias_grid = mean_grid - true_grid
        squared_error = (y - true_grid[None, :]) ** 2
        mse_grid = np.nanmean(squared_error, axis=0)
        out.update(
            {
                "true_density_grid": true_grid,
                "pointwise_bias": bias_grid,
                "pointwise_mse": mse_grid,
                "pointwise_squared_error_by_sim": squared_error,
            }
        )
    return out


def _collect_estimator_meta(
    estimator,
    empirical_winning_bid_mean: float,
    empirical_type1_win_share: float,
) -> dict:
    meta = {
        "empirical_winning_bid_mean": float(empirical_winning_bid_mean),
        "empirical_type1_win_share": float(empirical_type1_win_share),
    }
    for key in (
        "trim_pseudo_low_raw",
        "trim_pseudo_high_raw",
        "trim_pseudo_low_padded",
        "trim_pseudo_high_padded",
    ):
        value = getattr(estimator, key, None)
        if value is not None:
            meta[key] = float(value)
    for key in ("trim_pseudo_bounds_by_type", "trim_pseudo_bounds_padded_by_type"):
        bounds_by_type = getattr(estimator, key, None)
        if bounds_by_type:
            meta[key] = {
                int(type_id): (float(bounds[0]), float(bounds[1]))
                for type_id, bounds in bounds_by_type.items()
            }
    return meta


def _median_finite(values) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return np.nan
    return float(np.median(arr))


def _aggregate_meta_runs(meta_runs: list[dict]) -> dict:
    if not meta_runs:
        return {}

    out = {}
    trim_low_raw = []
    trim_high_raw = []
    trim_low_padded = []
    trim_high_padded = []
    trim_raw_by_type = {1: {"low": [], "high": []}, 2: {"low": [], "high": []}}
    trim_padded_by_type = {1: {"low": [], "high": []}, 2: {"low": [], "high": []}}
    winning_bid_means = []
    type1_win_shares = []

    for meta in meta_runs:
        low_raw = meta.get("trim_pseudo_low_raw", np.nan)
        high_raw = meta.get("trim_pseudo_high_raw", np.nan)
        if np.isfinite(low_raw) and np.isfinite(high_raw):
            trim_low_raw.append(float(low_raw))
            trim_high_raw.append(float(high_raw))

        low_padded = meta.get("trim_pseudo_low_padded", np.nan)
        high_padded = meta.get("trim_pseudo_high_padded", np.nan)
        if np.isfinite(low_padded) and np.isfinite(high_padded):
            trim_low_padded.append(float(low_padded))
            trim_high_padded.append(float(high_padded))

        raw_by_type = meta.get("trim_pseudo_bounds_by_type", {})
        padded_by_type = meta.get("trim_pseudo_bounds_padded_by_type", {})
        for type_id in (1, 2):
            # JSON-backed raw batches stringify type keys; live fits use ints.
            raw_bounds = raw_by_type.get(type_id, raw_by_type.get(str(type_id)))
            if raw_bounds is not None:
                trim_raw_by_type[type_id]["low"].append(raw_bounds[0])
                trim_raw_by_type[type_id]["high"].append(raw_bounds[1])
            padded_bounds = padded_by_type.get(type_id, padded_by_type.get(str(type_id)))
            if padded_bounds is not None:
                trim_padded_by_type[type_id]["low"].append(padded_bounds[0])
                trim_padded_by_type[type_id]["high"].append(padded_bounds[1])

        winning_bid_mean = float(meta.get("empirical_winning_bid_mean", np.nan))
        if np.isfinite(winning_bid_mean):
            winning_bid_means.append(winning_bid_mean)

        type1_win_share = float(meta.get("empirical_type1_win_share", np.nan))
        if np.isfinite(type1_win_share):
            type1_win_shares.append(type1_win_share)

    low_raw_median = _median_finite(trim_low_raw)
    high_raw_median = _median_finite(trim_high_raw)
    if np.isfinite(low_raw_median) and np.isfinite(high_raw_median):
        out["median_trim_pseudo_low_raw"] = low_raw_median
        out["median_trim_pseudo_high_raw"] = high_raw_median

    low_padded_median = _median_finite(trim_low_padded)
    high_padded_median = _median_finite(trim_high_padded)
    if np.isfinite(low_padded_median) and np.isfinite(high_padded_median):
        out["median_trim_pseudo_low_padded"] = low_padded_median
        out["median_trim_pseudo_high_padded"] = high_padded_median

    trim_bounds_raw_median_by_type = {}
    trim_bounds_padded_median_by_type = {}
    for type_id in (1, 2):
        raw_low_median = _median_finite(trim_raw_by_type[type_id]["low"])
        raw_high_median = _median_finite(trim_raw_by_type[type_id]["high"])
        if np.isfinite(raw_low_median) and np.isfinite(raw_high_median):
            trim_bounds_raw_median_by_type[type_id] = (raw_low_median, raw_high_median)

        padded_low_median = _median_finite(trim_padded_by_type[type_id]["low"])
        padded_high_median = _median_finite(trim_padded_by_type[type_id]["high"])
        if np.isfinite(padded_low_median) and np.isfinite(padded_high_median):
            trim_bounds_padded_median_by_type[type_id] = (padded_low_median, padded_high_median)

    if trim_bounds_raw_median_by_type:
        out["median_trim_pseudo_bounds_raw_by_type"] = trim_bounds_raw_median_by_type
    if trim_bounds_padded_median_by_type:
        out["median_trim_pseudo_bounds_padded_by_type"] = trim_bounds_padded_median_by_type

    if winning_bid_means:
        out["empirical_avg_winning_bid_mean"] = float(np.mean(np.asarray(winning_bid_means, dtype=float)))
        out["empirical_avg_winning_bid_variance"] = (
            float(np.var(np.asarray(winning_bid_means, dtype=float), ddof=1))
            if len(winning_bid_means) > 1
            else 0.0
        )
        out["empirical_avg_winning_bid_n"] = int(len(winning_bid_means))

    if type1_win_shares:
        out["empirical_type1_win_share_mean"] = float(np.mean(np.asarray(type1_win_shares, dtype=float)))
        out["empirical_type1_win_share_variance"] = (
            float(np.var(np.asarray(type1_win_shares, dtype=float), ddof=1))
            if len(type1_win_shares) > 1
            else 0.0
        )

    return out


def _validate_pooled_experiment(dgp, sample_kwargs, fit_kwargs, *, counterfactual=False):
    if (not getattr(dgp, "symmetric_equilibrium", False)
            or not sample_kwargs.get("winner_only") or not fit_kwargs.get("winner_only")
            or counterfactual):
        raise ValueError("Pooling requires a symmetric, winner-only two-group density experiment.")


def run_sim(
    dgp,
    make_estimator,
    L: int,
    I: int,
    seed: int,
    *,
    grid_size: int = 500,
    sample_kwargs=None,
    fit_kwargs=None,
    bandwidth_scalar: float = 1.0,
    paired_pool: bool = False,
) -> dict:
    """
    Run exactly one simulation draw (one seed) and return raw outputs.

    This is the single-iteration primitive used to define one Monte Carlo draw.
    """
    sample_kwargs = dict(sample_kwargs or {})
    fit_args = dict(fit_kwargs or {})
    if paired_pool:
        _validate_pooled_experiment(dgp, sample_kwargs, fit_args)
    bandwidth_scalar = float(bandwidth_scalar)
    if not np.isfinite(bandwidth_scalar) or bandwidth_scalar <= 0:
        raise ValueError("bandwidth_scalar must be a finite positive number.")

    sample_out = dgp.sample(int(L), int(I), int(seed), **sample_kwargs)
    empirical_winning_bid_mean = _extract_empirical_winning_bid_mean(sample_out)
    empirical_type1_win_share = _extract_empirical_type1_win_share(sample_out)
    data = sample_out

    estimator = make_estimator()
    fit_args.setdefault("grid_size", int(grid_size))
    estimator.fit(data, int(I), bandwidth_scalar=bandwidth_scalar, **fit_args)

    interior = None
    if getattr(estimator, "v_interior_low", None) is not None and getattr(estimator, "v_interior_high", None) is not None:
        interior = (float(estimator.v_interior_low), float(estimator.v_interior_high))

    meta = _collect_estimator_meta(
        estimator,
        empirical_winning_bid_mean,
        empirical_type1_win_share,
    )

    x = np.asarray(estimator.v_grid, dtype=float)
    is_multi_type = hasattr(estimator, "f1_on_v_grid") and hasattr(estimator, "f2_on_v_grid")
    if is_multi_type:
        y1 = np.asarray(estimator.f1_on_v_grid, dtype=float)
        y2 = np.asarray(estimator.f2_on_v_grid, dtype=float)
        y = np.vstack([y1, y2])
    else:
        y = np.asarray(estimator.f_on_v_grid, dtype=float)

    if np.asarray(x, dtype=float).size < 2:
        raise ValueError("Single simulation run produced no valid curve output.")

    out = {
        "seed": int(seed),
        "x": np.asarray(x, dtype=float),
        "y": np.asarray(y, dtype=float),
        "is_multi_type": bool(is_multi_type),
        "interior_interval": None if interior is None else (float(interior[0]), float(interior[1])),
        "meta": dict(meta or {}),
        "bandwidth_scalar": bandwidth_scalar,
    }
    if paired_pool:
        # One homogeneous auction sample, two treatments of the winner labels.
        # The one-active-type case uses exactly the split fit's empirical ranks.
        # Both reporting views use these same fitted curves.
        if not is_multi_type:
            raise ValueError("Pooling requires a two-type estimator.")
        bids = data["winning_bid"].to_numpy()
        pooled = make_estimator()
        args = dict(fit_args, n1=int(I), n2=0, bid_interior_bounds=None)
        pooled.fit((bids, np.ones(len(bids), dtype=int)), int(I), bandwidth_scalar=bandwidth_scalar, **args)
        if (not np.array_equal(estimator.b_nodes, pooled.b_nodes)
                or not np.array_equal(estimator.H_at_nodes, pooled.H_at_nodes)
                or estimator.h_r != pooled.h_r):
            raise ValueError("Matched fits disagree on bids, empirical ranks or first-stage bandwidth.")
        low, high = pooled.trim_pseudo_bounds_by_type[1]
        left, right = pooled.trim_pseudo_bounds_padded_by_type[1]
        out["paired_meta"] = dict(
            empirical_winning_bid_mean=empirical_winning_bid_mean,
            trim_pseudo_low_raw=low, trim_pseudo_high_raw=high,
            trim_pseudo_low_padded=left, trim_pseudo_high_padded=right,
        )
        out["y"] = np.vstack([y, pooled.f1_on_v_grid])
    return out


def run_simulation(
    dgp,
    make_estimator,
    L: int,
    I: int,
    n_sims: int = 10,
    seeds=None,
    percentiles=(5, 50, 95),
    grid_size: int = 500,
    sample_kwargs=None,
    fit_kwargs=None,
    bandwidth_scalar: float = 1.0,
    n_jobs: int = 1,
    progress_every: int = 10,
    true_density=None,
    paired_pool: bool = False,
):
    """Fit each seed and aggregate density estimates and errors.

    With paired_pool=True, fit each sample both ways and return summaries
    under "pooled" and "split". Ordinary runs return one summary.
    """
    if seeds is None:
        seeds = range(1, n_sims + 1)
    seeds = [int(seed) for seed in seeds]
    if len(seeds) != n_sims:
        raise ValueError("Length of seeds must match n_sims.")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Simulation seeds must be unique.")
    seeds.sort()
    sample_kwargs = dict(sample_kwargs or {})
    fit_kwargs = dict(fit_kwargs or {})
    if paired_pool:
        _validate_pooled_experiment(dgp, sample_kwargs, fit_kwargs)
    run_outputs = []
    total = len(seeds)


    def _maybe_report(done_count):
        if progress_every and (done_count % int(progress_every) == 0 or done_count == total):
            print(f"Completed {done_count}/{total} simulations")

    def _run_one(seed: int) -> dict:
        return run_sim(
            dgp=dgp,
            make_estimator=make_estimator,
            L=int(L),
            I=int(I),
            seed=int(seed),
            grid_size=int(grid_size),
            sample_kwargs=sample_kwargs,
            fit_kwargs=fit_kwargs,
            bandwidth_scalar=bandwidth_scalar,
            paired_pool=paired_pool,
        )

    def _compute_seed_batch(seed_batch: list[int]) -> list[dict]:
        if n_jobs is None or int(n_jobs) <= 1:
            return [_run_one(seed) for seed in seed_batch]
        with ThreadPoolExecutor(max_workers=int(n_jobs)) as executor:
            futures = [executor.submit(_run_one, seed) for seed in seed_batch]
            return [future.result() for future in as_completed(futures)]

    for start in range(0, total, 50):
        run_outputs.extend(_compute_seed_batch(seeds[start:start + 50]))
        _maybe_report(len(run_outputs))
    run_outputs.sort(key=lambda item: int(item["seed"]))

    if paired_pool:
        return {
            variant: _aggregate_simulations(
                run_outputs, dgp, true_density=(
                    _resolve_true_density_for_type(true_density, 1) if variant == "pooled" else true_density
                ), percentiles=percentiles, variant=variant,
            )
            for variant in ("pooled", "split")
        }
    return _aggregate_simulations(
        run_outputs, dgp, true_density=true_density, percentiles=percentiles,
    )


def _aggregate_simulations(
    run_outputs, dgp, *, true_density, percentiles, variant=None,
):
    """Summarize already fitted seed records; never sample, fit or load batches."""
    curves = []
    interior_lows = []  #the grid value that is not trimmed for each simulation
    interior_highs = []
    multi_type = False
    meta_runs = []
    for run_out in run_outputs:
        x = np.asarray(run_out["x"], dtype=float)
        y = np.asarray(run_out["y"], dtype=float)
        meta = dict(run_out.get("meta", {}))
        if variant:
            if y.shape != (3, len(x)) or "paired_meta" not in run_out:
                raise ValueError("Incomplete paired winner-only density estimates.")
            if variant == "pooled":
                y, meta = y[2], run_out["paired_meta"]
            else:
                y = y[:2]
        multi_type = multi_type or (variant != "pooled" and bool(run_out.get("is_multi_type", False)))
        curves.append((x, y))
        interior = run_out.get("interior_interval")
        if interior is not None:
            interior_lows.append(float(interior[0]))
            interior_highs.append(float(interior[1]))
        if meta:
            meta_runs.append(meta)
    if not curves:
        raise ValueError("No valid simulation outputs to aggregate.")


    x_values = np.array([curve[0] for curve in curves])
    y_values = np.array([curve[1] for curve in curves])
    if multi_type:
        perc = np.nanpercentile(y_values, percentiles, axis=0)
        results_by_type = {}
        for idx, t in enumerate((1, 2)):
            results_by_type[t] = {f"p{p}": perc[i, idx] for i, p in enumerate(percentiles)}
            results_by_type[t]["mean"] = np.nanmean(y_values[:, idx], axis=0)
            if 50 not in percentiles:
                results_by_type[t]["median"] = np.nanpercentile(y_values[:, idx], 50, axis=0)
        results = results_by_type
    else:
        perc = np.nanpercentile(y_values, percentiles, axis=0)
        results = {f"p{p}": perc[i] for i, p in enumerate(percentiles)}
        results["mean"] = np.nanmean(y_values, axis=0)
        if 50 not in percentiles:
            results["median"] = np.nanpercentile(y_values, 50, axis=0)


    output = {
        "x": np.nanmedian(x_values, axis=0),
        "x_values": x_values,
        "y_values": y_values,
        "curves": results,
        "n_sims": len(curves),
        "bandwidth_scalar": run_outputs[0]["bandwidth_scalar"],
    }
    if multi_type:
        output["curves_by_type"] = results
        output["y_values_by_type"] = y_values


    value_support = (
        (float(dgp.a), float(dgp.b))
        if hasattr(dgp, "a") and hasattr(dgp, "b")
        else None
    )
    if multi_type:
        pointwise_variance_by_type = {}
        pointwise_bias_by_type = {}
        pointwise_mse_by_type = {}
        true_density_grid_by_type = {}
        pointwise_squared_error_by_sim_by_type = {}
        full_support_metrics_by_type = {}
        for idx, t in enumerate((1, 2)):
            td_fn = _resolve_true_density_for_type(true_density, t)
            metrics = _compute_pointwise_density_metrics(output["x"], y_values[:, idx, :], td_fn)
            pointwise_variance_by_type[t] = metrics["pointwise_variance"]
            if "pointwise_bias" in metrics:
                pointwise_bias_by_type[t] = metrics["pointwise_bias"]
                pointwise_mse_by_type[t] = metrics["pointwise_mse"]
                true_density_grid_by_type[t] = metrics["true_density_grid"]
                pointwise_squared_error_by_sim_by_type[t] = metrics["pointwise_squared_error_by_sim"]
                if value_support is not None:
                    full_support_metrics_by_type[t] = full_support_density_error_metrics(
                        output["x"], y_values[:, idx, :], td_fn, value_support
                    )
        output["pointwise_variance_by_type"] = pointwise_variance_by_type
        if pointwise_bias_by_type:
            output["pointwise_bias_by_type"] = pointwise_bias_by_type
            output["pointwise_mse_by_type"] = pointwise_mse_by_type
            output["true_density_grid_by_type"] = true_density_grid_by_type
            output["pointwise_squared_error_by_sim_by_type"] = pointwise_squared_error_by_sim_by_type
        if full_support_metrics_by_type:
            output["full_support_metrics_by_type"] = full_support_metrics_by_type
    else:
        metrics = _compute_pointwise_density_metrics(output["x"], y_values, true_density)
        output["pointwise_variance"] = metrics["pointwise_variance"]
        if "pointwise_bias" in metrics:
            output["pointwise_bias"] = metrics["pointwise_bias"]
            output["pointwise_mse"] = metrics["pointwise_mse"]
            output["true_density_grid"] = metrics["true_density_grid"]
            output["pointwise_squared_error_by_sim"] = metrics["pointwise_squared_error_by_sim"]
            if value_support is not None:
                output["full_support_metrics"] = full_support_density_error_metrics(
                    output["x"], y_values, true_density, value_support
                )
    if interior_lows and interior_highs:
        output["unbiased_interval"] = (max(interior_lows), min(interior_highs))


    output.update(_aggregate_meta_runs(meta_runs))
    return output
