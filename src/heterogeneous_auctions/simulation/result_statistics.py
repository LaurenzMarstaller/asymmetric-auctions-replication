"""Statistics for Table 1 and the simulation text, and the Figure 6 plot."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid

from .cdf_counterfactuals import CDF_METHODS

# Target, estimator, scenario and reported group; asymmetric rows share one fit.
SYMMETRY_CELLS = (
    ("f1", "pooled", "homo_winner", "overall"),
    ("f1", "split", "placebo_winner", "type_1"),
    ("f1", "asymmetric", "hetero_winner", "type_1"),
    ("f2", "pooled", "homo_f2_winner", "overall"),
    ("f2", "split", "placebo_f2_winner", "type_2"),
    ("f2", "asymmetric", "hetero_winner", "type_2"),
)


def _select(table, scenario, group, size):
    selected = table.loc[
        table.scenario_id.eq(scenario)
        & table.type_label.eq(group)
        & table.L.eq(size)
        & np.isclose(table.bandwidth_scalar, 1)
    ]
    if selected.empty:
        raise ValueError(f"Missing paper density setting: {scenario}/{group}, L={size}, bandwidth=1.")
    return selected


def _integral_to(x, y, low, high):
    if low < x[0] or high > x[-1] or high <= low:
        raise ValueError("Saved density grid must cover the declared integration interval.")
    grid = np.r_[low, x[(x > low) & (x < high)], high]
    return float(trapezoid(np.interp(grid, x, y), grid))


def density_statistics(summary, pointwise, *, size=5000, support=(0.05, 2.5), lower_cut=0.5):
    """Six exact saved WMSEs; tail shares integrate saved pointwise MSE × truth.

    Boundary interpolation is explicit. Tail shares use the same pointwise-grid
    integral in numerator and denominator; WMSE table entries retain the saved
    seed-curve/full-support aggregate rather than reapproximating it.
    """
    rows = []
    for target, estimator, scenario, group in SYMMETRY_CELLS:
        selected = _select(summary, scenario, group, size)
        if len(selected) != 1:
            raise ValueError(f"Duplicate paper summary setting: {scenario}/{group}.")
        row = selected.iloc[0]
        curve = _select(pointwise, scenario, group, size).sort_values("pseudo_value")
        x = curve.pseudo_value.to_numpy(float)
        y = (curve.mse * curve.true_density).to_numpy(float)
        if len(x) < 2 or np.any(np.diff(x) <= 0) or not np.isfinite(y).all():
            raise ValueError(f"Invalid pointwise MSE grid: {scenario}/{group}.")
        total = _integral_to(x, y, *support)
        lower = _integral_to(x, y, support[0], lower_cut)
        rows.append(
            {
                "target": target,
                "estimator": estimator,
                "scenario_id": scenario,
                "type_label": group,
                "L": int(size),
                "bandwidth_scalar": 1.0,
                "n_sims": int(row.n_sims),
                "seed_start": int(row.seed_start),
                "seed_end": int(row.seed_end),
                "weighted_mse": float(row.weighted_mean_mse),
                "lower_cut": lower_cut,
                "lower_tail_weighted_error": lower,
                "pointwise_total_weighted_error": total,
                "lower_tail_error_share": lower / total if total else np.nan,
                "median_lower_boundary": float(row.median_trim_pseudo_low_padded),
                "median_upper_boundary": float(row.median_trim_pseudo_high_padded),
                "empirical_type1_win_share": float(row.empirical_type1_win_share_mean),
            }
        )
    table = pd.DataFrame(rows)
    if table[["n_sims", "seed_start", "seed_end"]].drop_duplicates().shape[0] != 1:
        raise ValueError("Symmetry comparisons require identical replication counts and seed ranges.")
    metrics = {}
    for target in ("f1", "f2"):
        values = table.loc[table.target.eq(target)].set_index("estimator").weighted_mse
        metrics[f"{target}_pooling_reduction_percent"] = 100 * (1 - values.pooled / values.split)
        metrics[f"{target}_asymmetry_change_percent"] = 100 * (values.asymmetric / values.split - 1)
    split = table.loc[(table.target == "f1") & (table.estimator == "split")].iloc[0]
    asymmetric = table.loc[(table.target == "f1") & (table.estimator == "asymmetric")].iloc[0]
    metrics.update(
        homogeneous_type1_win_share=float(split.empirical_type1_win_share),
        homogeneous_type2_win_share=float(1 - split.empirical_type1_win_share),
        asymmetric_type1_win_share=float(asymmetric.empirical_type1_win_share),
        asymmetric_type2_win_share=float(1 - asymmetric.empirical_type1_win_share),
    )
    return table, metrics


def plot_symmetry_comparison(density, statistics, output_dir, *, size=5000):
    """Three stacked F1 density panels, including exact saved empirical envelopes."""
    from .diagnostics import _get_pyplot

    plt = _get_pyplot()
    fig, axes = plt.subplots(3, 1, figsize=(6.3, 7.2), sharex=True, sharey=True)
    titles = (
        "(a) Symmetric bidders: pooled estimator",
        "(b) Symmetric bidders: two-type estimator",
        "(c) Asymmetric bidders: two-type estimator",
    )
    highest = 0.0
    try:
        for ax, (_, _, scenario, group), title in zip(axes, SYMMETRY_CELLS[:3], titles):
            curve = _select(density, scenario, group, size).sort_values("pseudo_value")
            row = statistics.loc[statistics.scenario_id.eq(scenario) & statistics.target.eq("f1")].iloc[0]
            x = curve.pseudo_value.to_numpy(float)
            highest = max(
                highest, float(np.nanmax(curve[["density_p95", "density_mean", "density_median", "true_density"]]))
            )
            ax.fill_between(
                x,
                curve.density_p5.to_numpy(float),
                curve.density_p95.to_numpy(float),
                color="steelblue",
                alpha=0.2,
                label="5th–95th percentiles",
            )
            ax.plot(x, curve.density_median, color="navy", label="Median estimate")
            ax.plot(x, curve.density_mean, color="darkorange", ls="--", label="Mean estimate")
            ax.plot(x, curve.true_density, color="firebrick", label="True density")
            for bound in (row.median_lower_boundary, row.median_upper_boundary):
                if np.isfinite(bound):
                    ax.axvline(bound, color="gray", ls="--", lw=0.8)
            ax.set(title=title, ylabel="Density", xlim=(0, 2.6))
            ax.set_ylabel("Density", fontsize=9)
            ax.tick_params(labelsize=8)
            ax.title.set_fontsize(9)
            ax.text(
                0.98,
                0.92,
                f"Weighted MSE = {row.weighted_mse:.4f}",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=8,
            )
        # Shared scale includes all three panels before limits are fixed.
        axes[0].set_ylim(0, highest * 1.05)
        axes[-1].set_xlabel("Valuation", fontsize=9)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=8)
        fig.subplots_adjust(left=0.11, right=0.98, bottom=0.07, top=0.90, hspace=0.28)
        paths = []
        for extension in ("pdf", "png"):
            path = Path(output_dir) / f"density_winner_only_asymmetry_comparison_L{size}_bw1.{extension}"
            fig.savefig(path, dpi=200)
            paths.append(path)
        return paths
    finally:
        plt.close(fig)


def cdf_statistics(records, references):
    """Paired completion widths, descriptive bracketing and recovered tail mass.

    All comparisons use the graph's common sample: every one of the fifteen
    method/composition estimates must be finite. Failed seeds remain in the
    attempted counts. Tail diagnostics use that same common sample.
    """
    compositions = references["compositions"]
    columns = [f"{c}__{m}" for c in compositions for m in CDF_METHODS]
    missing = set(["L", "seed", "diagnostics", *columns]) - set(records)
    if missing:
        raise ValueError(f"Missing CDF paper columns: {sorted(missing)}")
    if records.duplicated(["L", "seed"]).any():
        raise ValueError("Duplicate sample-size/seed records in CDF paper input.")
    rows, tails = [], []
    for size, group in records.groupby("L", sort=True):
        matched = group.loc[np.isfinite(group[columns].to_numpy(float)).all(axis=1)]
        for composition in compositions:
            truth = float(references["spa"][composition])
            low = matched[f"{composition}__pessimistic"].to_numpy(float)
            high = matched[f"{composition}__optimistic"].to_numpy(float)
            norm = matched[f"{composition}__normalize"].to_numpy(float)
            tolerance = 1e-12 * np.maximum(1, np.maximum(abs(low), abs(high)))
            if np.any(low > high + tolerance):
                raise ValueError("Pessimistic revenue exceeds optimistic revenue.")
            brackets = (low <= truth) & (truth <= high)
            row = {
                "L": int(size),
                "composition": composition,
                "attempted": len(group),
                "matched_valid": len(matched),
                "excluded": len(group) - len(matched),
                "truth": truth,
                "mean_completion_width": float(np.mean(high - low)) if len(low) else np.nan,
                "bracketing_count": int(brackets.sum()),
                "bracketing_share": float(brackets.mean()) if len(low) else np.nan,
                "normalized_outside_completion_count": int(((norm < low) | (norm > high)).sum()),
            }
            for method in CDF_METHODS:
                values = matched[f"{composition}__{method}"].to_numpy(float)
                row[f"mean_{method}"] = float(values.mean()) if len(values) else np.nan
            rows.append(row)
        diagnostics = [json.loads(value) for value in matched.diagnostics]
        for method in CDF_METHODS:
            for bidder_type in ("type1", "type2"):
                items = [value[method][bidder_type] for value in diagnostics]
                row = {
                    "L": int(size),
                    "method": method,
                    "bidder_type": bidder_type,
                    "attempted": len(group),
                    "matched_valid": len(items),
                }
                for key in (
                    "finite_mass",
                    "lower_infinite_mass",
                    "upper_infinite_mass",
                    "lower_tail_mass",
                    "upper_tail_mass",
                    "retained_mass",
                ):
                    values = np.array([item[key] for item in items], dtype=float)
                    row[f"mean_{key}"] = float(values.mean()) if len(values) else np.nan
                tails.append(row)
    return pd.DataFrame(rows), pd.DataFrame(tails)

