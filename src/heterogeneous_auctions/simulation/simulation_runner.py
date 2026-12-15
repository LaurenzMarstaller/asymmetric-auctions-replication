from __future__ import annotations


import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .counterfactuals_from_fit import (
    baseline_revenues,
    counterfactual_add_type1,
    counterfactual_add_type2,
    counterfactual_spa,
    expected_fpa_revenue_two_types_from_value_pdfs_and_strategies,
    expected_spa_revenue_two_types_from_cdfs,
    solve_asym_fpa_from_value_pdf,
)
from .scenario_metrics import (
    BASELINE_REVENUE_SPECS,
    COUNTERFACTUAL_MODES,
    COUNTERFACTUAL_REVENUE_SPECS,
    COUNTERFACTUAL_TARGETS,
    counterfactual_environment,
    full_support_density_error_metrics,
)
from .raw_batches import (
    RawBatchError,
    configuration_hash,
    raw_batch_relative_path,
    read_raw_batch,
    resolve_calculation_manifest,
    write_raw_batch,
)
from .provenance import implementation_provenance, scientific_configuration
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


def _counterfactual_targets_from_config(config: dict | None) -> tuple[str, ...]:
    """Return a validated, de-duplicated list of requested revenue targets."""

    cfg = dict(config or {})
    default_targets = COUNTERFACTUAL_TARGETS if cfg.get("shared_normalized_primitives", False) else COUNTERFACTUAL_TARGETS[:4]
    raw_targets = cfg.get("counterfactual_targets", default_targets)
    if isinstance(raw_targets, str):
        raw_targets = [raw_targets]
    try:
        requested = list(raw_targets)
    except TypeError as exc:
        raise ValueError(
            "counterfactual_targets must be a target name or an iterable of target names."
        ) from exc
    if not requested:
        raise ValueError("counterfactual_targets must contain at least one target.")

    targets: list[str] = []
    for raw_target in requested:
        target = str(raw_target).strip().lower()
        if target not in COUNTERFACTUAL_TARGETS:
            choices = ", ".join(COUNTERFACTUAL_TARGETS)
            raise ValueError(
                f"Unknown counterfactual target {raw_target!r}. Expected one of: {choices}."
            )
        if target not in targets:
            targets.append(target)
    return tuple(targets)


def _mass_completion_modes_for_runner(config: dict | None) -> tuple[str, ...]:
    """Mirror the public completion-mode configuration for failure placeholders."""

    cfg = dict(config or {})
    raw_modes = cfg.get("mass_completion_modes", COUNTERFACTUAL_MODES)
    if isinstance(raw_modes, str):
        raw_modes = [raw_modes]
    try:
        requested = list(raw_modes)
    except TypeError as exc:
        raise ValueError(
            "mass_completion_modes must be a mode name or an iterable of mode names."
        ) from exc

    modes: list[str] = []
    for raw_mode in requested:
        mode = str(raw_mode).strip().lower()
        if mode not in COUNTERFACTUAL_MODES:
            choices = ", ".join(COUNTERFACTUAL_MODES)
            raise ValueError(
                f"Unknown mass completion mode {raw_mode!r}. Expected one of: {choices}."
            )
        if mode not in modes:
            modes.append(mode)
    return tuple(modes or ("normalize",))


def _fpa_counterfactual_config(config: dict | None) -> dict:
    """Allow exploratory FPA normalization independently of SPA completions."""

    cfg = dict(config or {})
    if "fpa_mass_completion_modes" in cfg:
        modes = _mass_completion_modes_for_runner(
            {"mass_completion_modes": cfg["fpa_mass_completion_modes"]}
        )
        cfg["mass_completion_modes"] = list(modes)
        if modes == ("normalize",):
            # Normalization uses the fitted density, not a retained CDF region.
            # SPA reliability failures must not suppress this exploratory target.
            cfg.pop("interior_inference_region", None)
    return cfg




def _compute_counterfactual_row(
    estimator,
    data,
    seed: int,
    counterfactual_config: dict | None = None,
) -> dict:
    """Compute only the configured post-fit revenue targets for one seed."""

    cfg = dict(counterfactual_config or {})
    targets = _counterfactual_targets_from_config(cfg)
    modes = _mass_completion_modes_for_runner(cfg)
    fpa_cfg = _fpa_counterfactual_config(cfg)
    fpa_modes = _mass_completion_modes_for_runner(fpa_cfg)
    if cfg.get("shared_normalized_primitives", False):
        from .counterfactuals_from_fit import compute_counterfactual_suite

        if "fpa_mass_completion_modes" in cfg and fpa_modes != ("normalize",):
            raise ValueError("The shared-primitives suite supports normalized FPA only.")
        suite_cfg = {**cfg, "counterfactual_targets": list(targets), "mass_completion_modes": list(modes)}
        return {
            **compute_counterfactual_suite(estimator, data=data, config=suite_cfg),
            "seed": int(seed),
            "shared_normalized_primitives": True,
            "baseline_n1": int(estimator.n1),
            "baseline_n2": int(estimator.n2),
        }
    if {"spa_add_type1", "spa_add_type2"}.intersection(targets):
        raise ValueError("SPA entry targets require shared_normalized_primitives=True.")
    row = {"seed": int(seed), "counterfactual_error": ""}
    errors: list[str] = []

    if "baseline" in targets:
        try:
            row.update(baseline_revenues(estimator, data=data, config=fpa_cfg))
        except Exception as exc:  # pragma: no cover - defensive
            row.update({"rev_fpa_structural": np.nan, "rev_fpa_observed": np.nan})
            errors.append(f"baseline_revenues: {exc}")

    if "spa" in targets:
        try:
            row.update(counterfactual_spa(estimator, data=data, config=cfg))
        except Exception as exc:  # pragma: no cover - defensive
            row["rev_spa_hat"] = np.nan
            for mode in modes:
                row[f"rev_spa_hat_{mode}"] = np.nan
            errors.append(f"counterfactual_spa: {exc}")

    for target, label, suffix, evaluator in (
        ("add_type1", "type1", "t1", counterfactual_add_type1),
        ("add_type2", "type2", "t2", counterfactual_add_type2),
    ):
        if target not in targets:
            continue
        # Isolate modes so an exhausted solve cannot erase earlier successes
        # or label later, unattempted modes as failed solver attempts.
        results_by_mode = {}
        for mode in fpa_modes:
            metric = f"rev_fpa_cf_add_{suffix}_hat_{mode}"
            first = f"counterfactual_add_{label}_{mode}_first_attempt_succeeded"
            try:
                result = evaluator(estimator, data=data, config={
                    **fpa_cfg, "mass_completion_modes": [mode],
                })
                row.update({key: value for key, value in result.items()
                            if key not in {f"rev_fpa_cf_add_{suffix}_hat",
                                           f"counterfactual_{suffix}_result",
                                           f"counterfactual_{suffix}_results_by_mass"}})
                results_by_mode.update(result.get(f"counterfactual_{suffix}_results_by_mass", {}))
                row[metric + "_status"] = "ok"
                row[metric + "_error"] = ""
                row[metric + "_solver_attempted"] = True
                row[metric + "_solver_converged"] = True
            except Exception as exc:
                row[metric] = np.nan
                row[metric + "_status"] = "failed"
                row[metric + "_error"] = str(exc)
                row[metric + "_solver_attempted"] = bool(getattr(exc, "solver_attempted", False))
                row[metric + "_solver_converged"] = False
                row[first] = False
                errors.append(f"counterfactual_add_{label}_{mode}: {exc}")
        primary = "normalize" if "normalize" in fpa_modes else fpa_modes[0]
        row[f"rev_fpa_cf_add_{suffix}_hat"] = row[f"rev_fpa_cf_add_{suffix}_hat_{primary}"]
        row[f"counterfactual_{suffix}_results_by_mass"] = results_by_mode
        if primary in results_by_mode:
            row[f"counterfactual_{suffix}_result"] = results_by_mode[primary]

    row["counterfactual_error"] = " | ".join(errors)
    return row




def _aggregate_metric_stats(values: np.ndarray) -> tuple[float, float, int, float, float]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return np.nan, np.nan, 0, np.nan, np.nan
    mean_val = float(np.mean(finite))
    var_val = float(np.var(finite, ddof=1)) if finite.size > 1 else 0.0
    p5, p95 = np.percentile(finite, [5, 95])
    return mean_val, var_val, int(finite.size), float(p5), float(p95)


def build_counterfactual_revenue_summary(counterfactual_runs: pd.DataFrame, theory: dict) -> pd.DataFrame:
    if counterfactual_runs.empty:
        return pd.DataFrame()
    records = []
    shared = (
        "shared_normalized_primitives" in counterfactual_runs
        and counterfactual_runs["shared_normalized_primitives"].fillna(False).all()
    )
    n1 = theory.get("baseline_n1", counterfactual_runs.get("baseline_n1", pd.Series([np.nan])).iloc[0])
    n2 = theory.get("baseline_n2", counterfactual_runs.get("baseline_n2", pd.Series([np.nan])).iloc[0])

    def metric_stats(source):
        values = pd.to_numeric(counterfactual_runs[source], errors="coerce").to_numpy(dtype=float)
        status_column = f"{source}_status"
        if status_column in counterfactual_runs:
            values = np.where(counterfactual_runs[status_column].eq("ok"), values, np.nan)
        stats = _aggregate_metric_stats(values)
        valid_n = stats[2]
        attempted_n = len(values)
        return stats, {
            "attempted_n": attempted_n,
            "failed_n": attempted_n - valid_n,
            "valid_share": valid_n / attempted_n if attempted_n else np.nan,
        }

    def reference_fields(true_metric, mode):
        oracle = {"oracle_metric": true_metric, "oracle_value": float(theory.get(true_metric, np.nan))}
        normalized_metric = f"{true_metric}_normalized_fixed_b1"
        if mode == "normalize" and normalized_metric in theory:
            return {
                "true_metric": normalized_metric,
                "true_value": float(theory[normalized_metric]),
                "reference_kind": "population_normalized_fixed_B1",
                **oracle,
            }
        completion_metric = f"{true_metric}_{mode}"
        if mode in {"pessimistic", "optimistic"} and completion_metric in theory:
            return {
                "true_metric": completion_metric,
                "true_value": float(theory[completion_metric]),
                "reference_kind": "population_spa_completion",
                **oracle,
            }
        return {
            "true_metric": true_metric,
            "true_value": float(theory.get(true_metric, np.nan)),
            "reference_kind": "full_support_oracle",
            **oracle,
        }

    for mechanism, source, true_metric in BASELINE_REVENUE_SPECS:
        if source not in counterfactual_runs.columns:
            continue
        (mean, variance, n, p5, p95), validity = metric_stats(source)
        mode = "normalize" if shared and mechanism == "baseline_fpa_structural" else "not_applicable"
        records.append(
            {
                "mechanism": mechanism,
                "mass_completion": mode,
                **counterfactual_environment(mechanism, n1, n2),
                "estimated_metric": source,
                "estimated_mean": mean,
                "estimated_variance": variance,
                "estimated_n": n,
                "estimated_p5": p5,
                "estimated_p95": p95,
                **validity,
                **reference_fields(true_metric, mode),
            }
        )

    for mode in COUNTERFACTUAL_MODES:
        for mechanism, source, true_metric in COUNTERFACTUAL_REVENUE_SPECS:
            source_column = f"{source}_{mode}"
            if source_column not in counterfactual_runs.columns:
                continue
            (mean, variance, n, p5, p95), validity = metric_stats(source_column)
            records.append(
                {
                    "mechanism": mechanism,
                    "mass_completion": mode,
                    **counterfactual_environment(mechanism, n1, n2),
                    "estimated_metric": source_column,
                    "estimated_mean": mean,
                    "estimated_variance": variance,
                    "estimated_n": n,
                    "estimated_p5": p5,
                    "estimated_p95": p95,
                    **validity,
                    **reference_fields(true_metric, mode),
                }
            )
    return pd.DataFrame(records)


def build_counterfactual_solver_summary(counterfactual_runs: pd.DataFrame) -> pd.DataFrame:
    records = []
    for mode in COUNTERFACTUAL_MODES:
        for bidder_type in ("type1", "type2"):
            source = f"counterfactual_add_{bidder_type}_{mode}_first_attempt_succeeded"
            suffix = "t1" if bidder_type == "type1" else "t2"
            metric = f"rev_fpa_cf_add_{suffix}_hat_{mode}"
            first = counterfactual_runs.get(source, pd.Series(index=counterfactual_runs.index, dtype=object))
            converged = counterfactual_runs.get(metric + "_solver_converged", pd.Series(index=counterfactual_runs.index, dtype=object))
            status = counterfactual_runs.get(metric + "_status", pd.Series(index=counterfactual_runs.index, dtype=object))
            explicit = counterfactual_runs.get(metric + "_solver_attempted", pd.Series(index=counterfactual_runs.index, dtype=object))
            attempted = explicit.eq(True) | (explicit.isna() & (first.notna() | converged.notna()))
            preparation_failures = int((explicit.eq(False) & status.eq("failed")).sum())
            if not attempted.any():
                continue
            observed = first.loc[attempted].eq(True)
            success_count = int(observed.sum())
            attempt_count = int(observed.size)
            records.append(
                {
                    "bidder_type": bidder_type,
                    "mass_completion": mode,
                    "diagnostic": "first_attempt_succeeded",
                    "success_count": success_count,
                    "attempt_count": attempt_count,
                    "preparation_failure_count": preparation_failures,
                    "success_percentage": (
                        float(100.0 * success_count / attempt_count) if attempt_count else np.nan
                    ),
                }
            )
    for bidder_type, mechanism, metric in (
        ("baseline", "baseline_fpa_structural", "rev_fpa_structural"),
        ("type1", "add_one_type1", "rev_fpa_cf_add_t1_hat_normalize"),
        ("type2", "add_one_type2", "rev_fpa_cf_add_t2_hat_normalize"),
    ):
        if counterfactual_runs.empty:
            break
        column = f"{metric}_solver_converged"
        if column not in counterfactual_runs:
            continue
        explicit = counterfactual_runs.get(metric + "_solver_attempted", pd.Series(index=counterfactual_runs.index, dtype=object))
        attempted = explicit.eq(True) | (explicit.isna() & counterfactual_runs[column].notna())
        observed = counterfactual_runs.loc[attempted, column].eq(True)
        success_count, attempt_count = int(observed.sum()), int(observed.size)
        n1 = counterfactual_runs.get("baseline_n1", pd.Series([np.nan])).iloc[0]
        n2 = counterfactual_runs.get("baseline_n2", pd.Series([np.nan])).iloc[0]
        records.append({
            "bidder_type": bidder_type,
            "mass_completion": "normalize",
            "diagnostic": "solver_converged",
            **counterfactual_environment(mechanism, n1, n2),
            "success_count": success_count,
            "attempt_count": attempt_count,
            "preparation_failure_count": int(explicit.eq(False).sum()),
            "success_percentage": 100.0 * success_count / attempt_count if attempt_count else np.nan,
        })
    return pd.DataFrame(
        records,
        columns=[
            "bidder_type",
            "mass_completion",
            "diagnostic",
            "auction_format", "composition", "counterfactual_n1", "counterfactual_n2",
            "success_count",
            "attempt_count",
            "preparation_failure_count",
            "success_percentage",
        ],
    )




def _compute_theoretical_revenues(
    dgp,
    grid_size: int = 1500,
    counterfactual_targets=None,
    counterfactual_config: dict | None = None,
    bid_interior_bounds: tuple[float, float] | None = None,
    normalization_reference_grid: np.ndarray | None = None,
) -> dict:
    cfg = dict(counterfactual_config or {})
    out = {
        "theoretical_spa_revenue": np.nan,
        "theoretical_fpa_revenue": np.nan,
        "true_spa_revenue": np.nan,
        "true_fpa_revenue": np.nan,
        "rev_spa_true": np.nan,
        "rev_spa_cf_add_t1_true": np.nan,
        "rev_spa_cf_add_t2_true": np.nan,
        "rev_fpa_true": np.nan,
        "rev_fpa_cf_add_t1_true": np.nan,
        "rev_fpa_cf_add_t2_true": np.nan,
        "true_fpa_cf_add_t1_revenue": np.nan,
        "true_fpa_cf_add_t2_revenue": np.nan,
        "theoretical_revenue_error": "",
    }
    targets = _counterfactual_targets_from_config(
        {"counterfactual_targets": COUNTERFACTUAL_TARGETS}
        if counterfactual_targets is None
        else {"counterfactual_targets": counterfactual_targets}
    )
    required = ["dgp1", "dgp2", "n1", "n2", "a", "b"]
    if any(not hasattr(dgp, name) for name in required):
        out["theoretical_revenue_error"] = "dgp does not expose heterogeneous-theory attributes."
        return out

    errors: list[str] = []
    v_grid = np.linspace(float(dgp.a), float(dgp.b), int(grid_size))
    out.update(baseline_n1=int(dgp.n1), baseline_n2=int(dgp.n2))

    spa_compositions = (
        ("spa", "rev_spa_true", int(dgp.n1), int(dgp.n2)),
        ("spa_add_type1", "rev_spa_cf_add_t1_true", int(dgp.n1) + 1, int(dgp.n2)),
        ("spa_add_type2", "rev_spa_cf_add_t2_true", int(dgp.n1), int(dgp.n2) + 1),
    )
    for target, metric, n1, n2 in spa_compositions:
        if target not in targets:
            continue
        try:
            spa_true = expected_spa_revenue_two_types_from_cdfs(
                v_grid=v_grid,
                F1=dgp.dgp1.F,
                F2=dgp.dgp2.F,
                n1=n1,
                n2=n2,
            )
            out[metric] = float(spa_true)
            if target == "spa":
                out["theoretical_spa_revenue"] = float(spa_true)
                out["true_spa_revenue"] = float(spa_true)
        except Exception as exc:  # pragma: no cover - defensive
            errors.append(f"{target}: {exc}")

        if cfg.get("interior_inference_region") is not None:
            for mode in ("pessimistic", "optimistic"):
                completion_metric = f"{metric}_{mode}"
                out[completion_metric] = np.nan
                try:
                    out[completion_metric] = _population_spa_completion_revenue(
                        dgp, n1=n1, n2=n2, mode=mode,
                        interior=cfg["interior_inference_region"],
                    )
                except Exception as exc:
                    errors.append(f"{target}_{mode}: {exc}")

    if cfg.get("shared_normalized_primitives", False) and bid_interior_bounds is not None:
        reference_grid = (v_grid if normalization_reference_grid is None
                          else np.asarray(normalization_reference_grid, dtype=float))
        references, reference_errors = _population_normalized_revenues(
            dgp, v_grid=reference_grid, bid_bounds=bid_interior_bounds, targets=targets, config=cfg,
        )
        out.update(references)
        errors.extend(reference_errors)

    fpa_targets = {"baseline", "add_type1", "add_type2"}.intersection(targets)
    if not fpa_targets:
        out["theoretical_revenue_error"] = " | ".join(errors)
        return out

    try:
        f1_true = np.asarray(dgp.dgp1.pdf(v_grid), dtype=float)
        f2_true = np.asarray(dgp.dgp2.pdf(v_grid), dtype=float)
    except Exception as exc:  # pragma: no cover - defensive
        errors.append(f"value_pdfs: {exc}")
        out["theoretical_revenue_error"] = " | ".join(errors)
        return out

    if "baseline" in targets:
        try:
            fpa_true = expected_fpa_revenue_two_types_from_value_pdfs_and_strategies(
                v_grid=v_grid,
                f1_norm=f1_true,
                f2_norm=f2_true,
                beta1=dgp.bidOne,
                beta2=dgp.bidTwo,
                n1=int(dgp.n1),
                n2=int(dgp.n2),
            )
            out["theoretical_fpa_revenue"] = float(fpa_true)
            out["true_fpa_revenue"] = float(fpa_true)
            out["rev_fpa_true"] = float(fpa_true)
        except Exception as exc:  # pragma: no cover - defensive
            errors.append(f"baseline_fpa: {exc}")

    solver_kwargs = {
        "solver_n_grid": max(220, min(900, int(grid_size))),
        "solver_max_iter": 160,
        "solver_tol": 1e-10,
        "solver_relax": 0.65,
    }
    if cfg.get("shared_normalized_primitives", False):
        # Full-support oracle primitives must not undergo the estimator's
        # support trimming or smoothing before the equilibrium is solved.
        from .counterfactuals_from_fit import (
            prepare_shared_normalized_primitives,
            evaluate_shared_normalized_fpa,
        )

        oracle_cfg = {
            **cfg, **solver_kwargs,
            "support_lower_bound": float(dgp.a),
            "support_upper_bound": float(dgp.b),
            "normalization_smoothing_passes": 0,
            "normalization_quantile_trim": 0.0,
            "trim_mass_epsilon": 0.0,
            "trim_density_floor": 0.0,
        }
        try:
            primitives = prepare_shared_normalized_primitives(v_grid, f1_true, f2_true, config=oracle_cfg)
        except Exception as exc:
            primitives = None
            errors.append(f"oracle_primitives: {exc}")
        for target, metric, legacy_metric, n1, n2 in (
            ("add_type1", "rev_fpa_cf_add_t1_true", "true_fpa_cf_add_t1_revenue", int(dgp.n1) + 1, int(dgp.n2)),
            ("add_type2", "rev_fpa_cf_add_t2_true", "true_fpa_cf_add_t2_revenue", int(dgp.n1), int(dgp.n2) + 1),
        ):
            if target not in targets or primitives is None:
                continue
            try:
                revenue, _ = evaluate_shared_normalized_fpa(primitives, n1=n1, n2=n2, config=oracle_cfg)
                out[metric] = out[legacy_metric] = float(revenue)
            except Exception as exc:
                errors.append(f"{target}_fpa: {exc}")
        out["theoretical_revenue_error"] = " | ".join(errors)
        return out
    if "add_type1" in targets:
        try:
            beta1_t1, beta2_t1 = solve_asym_fpa_from_value_pdf(
                v_grid=v_grid,
                f1_pdf=f1_true,
                f2_pdf=f2_true,
                n1=int(dgp.n1) + 1,
                n2=int(dgp.n2),
                **solver_kwargs,
            )
            t1_true = expected_fpa_revenue_two_types_from_value_pdfs_and_strategies(
                v_grid=v_grid,
                f1_norm=f1_true,
                f2_norm=f2_true,
                beta1=beta1_t1,
                beta2=beta2_t1,
                n1=int(dgp.n1) + 1,
                n2=int(dgp.n2),
            )
            out["rev_fpa_cf_add_t1_true"] = float(t1_true)
            out["true_fpa_cf_add_t1_revenue"] = float(t1_true)
        except Exception as exc:  # pragma: no cover - defensive
            errors.append(f"add_type1_fpa: {exc}")

    if "add_type2" in targets:
        try:
            beta1_t2, beta2_t2 = solve_asym_fpa_from_value_pdf(
                v_grid=v_grid,
                f1_pdf=f1_true,
                f2_pdf=f2_true,
                n1=int(dgp.n1),
                n2=int(dgp.n2) + 1,
                **solver_kwargs,
            )
            t2_true = expected_fpa_revenue_two_types_from_value_pdfs_and_strategies(
                v_grid=v_grid,
                f1_norm=f1_true,
                f2_norm=f2_true,
                beta1=beta1_t2,
                beta2=beta2_t2,
                n1=int(dgp.n1),
                n2=int(dgp.n2) + 1,
            )
            out["rev_fpa_cf_add_t2_true"] = float(t2_true)
            out["true_fpa_cf_add_t2_revenue"] = float(t2_true)
        except Exception as exc:  # pragma: no cover - defensive
            errors.append(f"add_type2_fpa: {exc}")

    out["theoretical_revenue_error"] = " | ".join(errors)
    return out


def _population_spa_completion_revenue(dgp, *, n1: int, n2: int, mode: str, interior) -> float:
    """Integrate completed continuous population CDFs at fixed attachment points.

    The estimator's exact step-CDF integrator is intentionally not used for
    these smooth population primitives.
    """
    from scipy.integrate import quad
    from types import SimpleNamespace
    from .counterfactuals_from_fit import complete_primitive_cdf

    lower, upper = map(float, interior)
    a, b = float(dgp.a), float(dgp.b)
    completed = [
        complete_primitive_cdf(
            SimpleNamespace(cdf=distribution.F, reliable_bounds=(a, b)),
            completion_mode=mode,
            support_lower_bound=a, support_upper_bound=b,
            interior_lower=lower, interior_upper=upper,
        )
        for distribution in (dgp.dgp1, dgp.dgp2)
    ]

    def survival(v):
        F1, F2 = (float(distribution.cdf(v)) for distribution in completed)
        return 1.0 - (
            F1**n1 * F2**n2
            + n1 * (1.0 - F1) * F1**(n1 - 1) * F2**n2
            + n2 * (1.0 - F2) * F2**(n2 - 1) * F1**n1
        )

    area = sum(quad(survival, left, right, epsabs=1e-10, epsrel=1e-10)[0]
               for left, right in ((a, lower), (lower, upper), (upper, b)))
    return a + float(area)


def _population_normalized_revenues(dgp, *, v_grid, bid_bounds, targets, config):
    """Fixed-B1 population benchmarks under the same numerical preparation.

    Restrict each true density to its population inverse-bid image of B1,
    then apply the declared shared grid smoothing/cleanup/normalization.
    These are numerical population references, not finite-sample expectations.
    """
    from scipy.optimize import brentq
    from .counterfactuals_from_fit import (
        prepare_shared_normalized_primitives, evaluate_shared_normalized_fpa,
    )

    jobs = [
        ("baseline", "rev_fpa_true", "FPA", int(dgp.n1), int(dgp.n2)),
        ("add_type1", "rev_fpa_cf_add_t1_true", "FPA", int(dgp.n1) + 1, int(dgp.n2)),
        ("add_type2", "rev_fpa_cf_add_t2_true", "FPA", int(dgp.n1), int(dgp.n2) + 1),
        ("spa", "rev_spa_true", "SPA", int(dgp.n1), int(dgp.n2)),
        ("spa_add_type1", "rev_spa_cf_add_t1_true", "SPA", int(dgp.n1) + 1, int(dgp.n2)),
        ("spa_add_type2", "rev_spa_cf_add_t2_true", "SPA", int(dgp.n1), int(dgp.n2) + 1),
    ]
    jobs = [job for job in jobs if job[0] in targets]
    suffix = "_normalized_fixed_b1"
    out = {metric + suffix: np.nan for _, metric, _, _, _ in jobs}
    errors = []
    cfg = {**config, "support_lower_bound": float(dgp.a), "support_upper_bound": float(dgp.b)}
    try:
        lower_b, upper_b = map(float, bid_bounds)
        if not np.isfinite([lower_b, upper_b]).all() or lower_b >= upper_b:
            raise ValueError("Population normalized reference requires ordered finite B1 endpoints.")
        intervals, densities = [], []
        for distribution, bid_function in ((dgp.dgp1, dgp.bidOne), (dgp.dgp2, dgp.bidTwo)):
            inverse = [brentq(lambda value: float(bid_function(value)) - bid,
                              float(dgp.a), float(dgp.b), xtol=1e-12)
                       for bid in (lower_b, upper_b)]
            if inverse[0] >= inverse[1]:
                raise ValueError("Population inverse bid map gives an invalid retained interval.")
            intervals.append(inverse)
            density = np.asarray(distribution.pdf(v_grid), dtype=float)
            densities.append(np.where((v_grid >= inverse[0]) & (v_grid <= inverse[1]), density, 0.0))
        primitives = prepare_shared_normalized_primitives(v_grid, *densities, config=cfg)
        out["normalized_reference_diagnostics"] = {
            "bid_interior_bounds": [lower_b, upper_b],
            "population_value_intervals": intervals,
            "grid_size": len(v_grid),
            "input_grid_bounds": [float(v_grid[0]), float(v_grid[-1])],
            **primitives.diagnostics,
        }
    except Exception as exc:
        return out, [f"population_normalized_fixed_B1: {exc}"]
    for _, metric, mechanism, n1, n2 in jobs:
        try:
            if mechanism == "SPA":
                revenue = expected_spa_revenue_two_types_from_cdfs(
                    primitives.v_grid, primitives.cdf1, primitives.cdf2, n1=n1, n2=n2,
                )
            else:
                revenue, _ = evaluate_shared_normalized_fpa(primitives, n1=n1, n2=n2, config=cfg)
            out[metric + suffix] = float(revenue)
        except Exception as exc:
            errors.append(f"{metric}{suffix}: {exc}")
    return out, errors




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
    counterfactual: bool = False,
    counterfactual_config: dict | None = None,
    paired_pool: bool = False,
) -> dict:
    """
    Run exactly one simulation draw (one seed) and return raw outputs.

    This is the single-iteration primitive used to define one Monte Carlo draw.
    """
    sample_kwargs = dict(sample_kwargs or {})
    fit_args = dict(fit_kwargs or {})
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
        # Store all three curves atomically so resuming never resamples one arm.
        if not (is_multi_type and dgp.symmetric_equilibrium and fit_args.get("winner_only")) or counterfactual:
            raise ValueError("Pooling requires a symmetric, winner-only two-group density experiment.")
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
    if counterfactual:
        out["counterfactual_row"] = _compute_counterfactual_row(
            estimator=estimator,
            data=data,
            seed=int(seed),
            counterfactual_config=counterfactual_config,
        )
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
    keep_first_n: int = 0,
    n_jobs: int = 1,
    progress_every: int = 10,
    true_density=None,
    counterfactual: bool = False,
    counterfactual_config: dict | None = None,
    counterfactual_theory_grid_size: int = 1500,
    raw_batch_dir: Path | str | None = None,
    raw_batch_prefix: str = "simulation",
    raw_batch_size: int = 50,
    raw_batch_context: dict | None = None,
    compute_missing: bool = True,
    aggregate: bool = True,
    paired_view: str | None = None,
):
    """
    Run a DGP/estimator pair multiple times and return median/percentile curves.


    Parameters
    ----------
    dgp : object
        Must implement .sample(L, I, seed).
    make_estimator : callable
        Callable returning a fresh estimator instance (e.g. GPV_Estimator).
    L, I : int
        DGP auction size parameters.
    n_sims : int
        Number of Monte Carlo repetitions.
    seeds : iterable or None
        Optional seed list; if None uses range(1, n_sims + 1).
    percentiles : iterable
        Percentiles to compute across simulations.
    grid_size : int
        Number of points for the bid/value grids.
    sample_kwargs : dict or None
        Extra kwargs forwarded to dgp.sample.
    fit_kwargs : dict or None
        Extra kwargs forwarded to estimator.fit.
    bandwidth_scalar : float
        Positive scalar applied to rule-of-thumb estimator bandwidths.
    keep_first_n : int
        If positive, return a DataFrame of the first N simulation densities.
    n_jobs : int
        Number of worker threads for parallel runs; <=1 runs sequentially.
    progress_every : int
        Print progress every N completed simulations; set to 0 to disable.
    true_density : callable, dict, or None
        True density function for a homogeneous model, or a dictionary mapping
        bidder type to its true density function for a two-type model.
    counterfactual : bool
        If True, compute per-seed baseline/counterfactual revenues using
        counterfactual post-fit utilities.
    counterfactual_config : dict or None
        Optional kwargs forwarded to counterfactual utilities. The optional
        ``counterfactual_targets`` selects ``baseline``, ``spa``, ``add_type1``,
        ``add_type2``, ``spa_add_type1`` and ``spa_add_type2``. The last two
        require ``shared_normalized_primitives=True``, which uses common
        normalized distributions for all mechanisms and compositions. Legacy
        calls retain the four original default targets. ``fpa_mass_completion_modes``
        optionally overrides the SPA/shared modes for FPA calculations; using
        only ``normalize`` also removes the SPA fixed-CDF-region requirement
        from those exploratory FPA calculations.
    counterfactual_theory_grid_size : int
        Grid size used for theoretical SPA/FPA revenue integration when available.
    raw_batch_dir : path-like or None
        If provided, save each seed-level result to compressed raw batches here.
        Compatible existing batches are loaded, so interrupted runs resume safely.
    raw_batch_prefix : str
        Relative subdirectory identifying this scenario and parameter setting.
    raw_batch_size : int
        Number of seed-level results per raw batch.
    raw_batch_context : dict or None
        Extra stable metadata included in the compatibility fingerprint.
    compute_missing : bool
        If False, require every requested raw batch to exist. No DGP sampling or
        estimator fitting is performed; this is the local analysis path for
        existing fitted-seed batches.
    aggregate : bool
        If False, compute/validate raw batches and return their paths without
        retaining every seed result or building metrics in memory.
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
    counterfactual_config = dict(counterfactual_config or {})
    counterfactual_targets: tuple[str, ...] = ()
    if counterfactual:
        counterfactual_targets = _counterfactual_targets_from_config(counterfactual_config)
        _mass_completion_modes_for_runner(counterfactual_config)
        _fpa_counterfactual_config(counterfactual_config)
    if int(raw_batch_size) < 1:
        raise ValueError("raw_batch_size must be at least 1.")
    if (not compute_missing or not aggregate) and raw_batch_dir is None:
        raise ValueError("A raw_batch_dir is required for compute-only or analysis-only operation.")

    if paired_view is not None and (paired_view not in {"pooled", "split"} or raw_batch_dir is None):
        raise ValueError("A pooled or split view requires a common checkpoint directory.")
    run_outputs = []
    counterfactual_rows = []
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
            counterfactual=bool(counterfactual),
            counterfactual_config=counterfactual_config,
            paired_pool=paired_view is not None,
        )

    def _compute_seed_batch(seed_batch: list[int]) -> list[dict]:
        if n_jobs is None or int(n_jobs) <= 1:
            return [_run_one(seed) for seed in seed_batch]
        with ThreadPoolExecutor(max_workers=int(n_jobs)) as executor:
            futures = [executor.submit(_run_one, seed) for seed in seed_batch]
            return [future.result() for future in as_completed(futures)]

    raw_root = Path(raw_batch_dir) if raw_batch_dir is not None else None
    calculation_configuration = {
            "L": int(L),
            "I": int(I),
            "grid_size": int(grid_size),
            "sample_kwargs": sample_kwargs,
            "fit_kwargs": fit_kwargs,
            "bandwidth_scalar": float(bandwidth_scalar),
            "counterfactual": bool(counterfactual),
            "counterfactual_config": counterfactual_config,
            "context": dict(raw_batch_context or {}),
            "dgp": scientific_configuration(dgp),
            "estimator_factory": scientific_configuration(make_estimator),
        }
    if paired_view:
        calculation_configuration["matched_homogeneous_winners"] = True
    run_hash = configuration_hash(calculation_configuration)
    producing_provenance = None
    if raw_root is not None:
        identity_directory = (raw_root / raw_batch_relative_path(raw_batch_prefix, seeds)).parent
        producing_provenance = implementation_provenance(dgp, make_estimator)
        run_hash = resolve_calculation_manifest(
            identity_directory, calculation_configuration,
            producing_provenance, compute_missing=compute_missing,
        )
    completed = 0
    batch_paths: list[Path] = []
    for start in range(0, total, int(raw_batch_size)):
        if (raw_root is not None and compute_missing and
                implementation_provenance(dgp, make_estimator) != producing_provenance):
            raise RawBatchError("Scientific sources changed during computation; stop and use a new run directory.")
        seed_batch = seeds[start : start + int(raw_batch_size)]
        batch_outputs: list[dict]
        batch_path = (
            raw_root / raw_batch_relative_path(raw_batch_prefix, seed_batch)
            if raw_root is not None
            else None
        )
        if batch_path is not None and batch_path.is_file():
            try:
                batch_outputs = read_raw_batch(
                    batch_path,
                    expected_configuration_hash=run_hash,
                    expected_seeds=seed_batch,
                )
            except RawBatchError as exc:
                raise RawBatchError(f"Cannot resume from incompatible raw batch {batch_path}: {exc}") from exc
        else:
            if not compute_missing:
                raise RawBatchError(f"Required raw batch does not exist: {batch_path}")
            batch_outputs = _compute_seed_batch(seed_batch)
            if batch_path is not None:
                if implementation_provenance(dgp, make_estimator) != producing_provenance:
                    raise RawBatchError("Scientific sources changed during computation; refusing to save this batch.")
                write_raw_batch(batch_path, batch_outputs, run_configuration_hash=run_hash)
        if batch_path is not None:
            batch_paths.append(batch_path)
        if aggregate:
            run_outputs.extend(batch_outputs)
        completed += len(seed_batch)
        _maybe_report(completed)

    if not aggregate:
        return {
            "raw_batch_paths": batch_paths,
            "n_sims": total,
            "bandwidth_scalar": float(bandwidth_scalar),
            "configuration_hash": run_hash,
        }

    run_outputs.sort(key=lambda item: int(item["seed"]))

    counterfactual_theory = {}
    if counterfactual:
        theory_config = (
            {"counterfactual_config": counterfactual_config,
             "bid_interior_bounds": (fit_kwargs or {}).get("bid_interior_bounds"),
             "normalization_reference_grid": np.asarray(run_outputs[0]["x"], dtype=float)}
            if (counterfactual_config or {}).get("shared_normalized_primitives", False) else {}
        )
        counterfactual_theory = _compute_theoretical_revenues(
            dgp=dgp,
            grid_size=int(counterfactual_theory_grid_size),
            counterfactual_targets=counterfactual_targets,
            **theory_config,
        )


    curves = []
    interior_lows = []  #the grid value that is not trimmed for each simulation
    interior_highs = []
    multi_type = False
    meta_runs = []
    for run_out in run_outputs:
        x = np.asarray(run_out["x"], dtype=float)
        y = np.asarray(run_out["y"], dtype=float)
        meta = dict(run_out.get("meta", {}))
        if paired_view:
            if y.shape != (3, len(x)) or "paired_meta" not in run_out:
                raise RawBatchError("Incomplete paired winner-only checkpoint.")
            if paired_view == "pooled":
                y, meta = y[2], run_out["paired_meta"]
            else:
                y = y[:2]
        multi_type = multi_type or (paired_view != "pooled" and bool(run_out.get("is_multi_type", False)))
        curves.append((x, y))
        interior = run_out.get("interior_interval")
        if interior is not None:
            interior_lows.append(float(interior[0]))
            interior_highs.append(float(interior[1]))
        if meta:
            meta_runs.append(meta)
        counterfactual_row = run_out.get("counterfactual_row")
        if counterfactual_row is not None:
            counterfactual_rows.append(dict(counterfactual_row))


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
    if keep_first_n and keep_first_n > 0:
        n_keep = min(int(keep_first_n), y_values.shape[0])
        sim_cols = [f"sim_{i + 1}" for i in range(n_keep)]
        df_first = pd.DataFrame(y_values[:n_keep].T, columns=sim_cols)
        df_first.insert(0, "v_grid", x_values[0])
        output["first_sim_df"] = df_first


    if counterfactual:
        output.update(counterfactual_theory)


    if counterfactual and counterfactual_rows:
        cf_df = pd.DataFrame(counterfactual_rows).sort_values("seed").reset_index(drop=True)
        output["counterfactual_runs_df"] = cf_df
        output["counterfactual_revenue_summary"] = build_counterfactual_revenue_summary(
            cf_df, counterfactual_theory
        )
        output["counterfactual_solver_diagnostics"] = build_counterfactual_solver_summary(cf_df)


    return output
