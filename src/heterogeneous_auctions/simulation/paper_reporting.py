"""Reproduce manuscript tables, statistics and the appendix figure from saved CSVs.

No sampling or estimation occurs here. Inputs and exported artifact hashes are
recorded so publication copies can be traced to their original analysis tables.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid

from .cdf_counterfactuals import CDF_METHODS
from .provenance import implementation_provenance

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


def density_paper_statistics(summary, pointwise, *, size=5000, support=(0.05, 2.5), lower_cut=0.5):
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


def cdf_paper_statistics(records, references):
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


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_paper_report(
    analysis_root,
    *,
    include_density=True,
    cdf_study_dir=None,
    density_l=5000,
    support=(0.05, 2.5),
    require_paper_figures=False,
):
    """Write manuscript-ready tables/statistics and a hashed export mapping.

    Missing requested source tables/settings fail explicitly. CDF-only profiles
    set ``include_density=False``. No external manuscript files are overwritten.
    """
    root = Path(analysis_root)
    output = root / "paper"
    output.mkdir(parents=True, exist_ok=True)
    inputs, artifacts = [], []

    def read_csv(path):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Missing paper-report source table: {path}")
        inputs.append({"path": str(path.resolve()), "sha256": _sha256(path)})
        return pd.read_csv(path)

    def artifact(path, destination=None):
        path = Path(path)
        artifacts.append(
            {
                "path": str(path.relative_to(root)) if path.is_relative_to(root) else str(path.resolve()),
                "sha256": _sha256(path),
                "paper_destination": destination,
            }
        )

    if include_density:
        tables = {
            name: read_csv(root / "simulation_csvs" / f"{name}_metrics.csv")
            for name in ("summary", "pointwise", "density")
        }
        table, metrics = density_paper_statistics(
            tables["summary"], tables["pointwise"], size=density_l, support=support
        )
        path = output / "symmetry_statistics.csv"
        table.to_csv(path, index=False)
        artifact(path)
        path = output / "symmetry_prose_statistics.json"
        path.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
        artifact(path)
        pivot = table.pivot(index="estimator", columns="target", values="weighted_mse")
        lines = [r"\begin{tabular}{lrr}", r"Estimator & Weighted MSE $f_1$ & Weighted MSE $f_2$ \\"]
        for name in ("pooled", "split", "asymmetric"):
            lines.append(f"{name.title()} & {pivot.loc[name, 'f1']:.4f} & {pivot.loc[name, 'f2']:.4f}" + r" \\")
        path = output / "symmetry_table.tex"
        path.write_text("\n".join([*lines, r"\end{tabular}"]) + "\n")
        artifact(path)
        for path in plot_symmetry_comparison(tables["density"], table, output, size=density_l):
            artifact(path, "figures/simulations/" + path.name)
        required = (
            [("density_plots", f"density_hetero_winner_type_1_L{size}_bw1.png") for size in (500, 5000)]
            + [("density_plots", f"density_homo_all_L{size}_bw1.png") for size in (100, 1000)]
            + [
                ("MSE_pseudoval_plots", "pointwise_mse_by_L_hetero_winner_type_1_bw1.png"),
                ("MSE_pseudoval_plots", "pointwise_mse_by_bandwidth_hetero_winner_type_1_L2500.png"),
            ]
        )
        for folder, name in required:
            path = root / folder / name
            if path.exists():
                artifact(path, "figures/simulations/" + name)
            elif require_paper_figures:
                raise FileNotFoundError(f"Missing required paper figure: {path}")
    if cdf_study_dir is not None:
        cdf = Path(cdf_study_dir)
        manifest_path = cdf / "study_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        inputs.append({"path": str(manifest_path.resolve()), "sha256": _sha256(manifest_path)})
        records = read_csv(cdf / "counterfactual_estimates.csv")
        config = manifest.get("config", {})
        if not {"n_sims", "seed_start", "l_values"}.issubset(config):
            raise ValueError("CDF paper input requires manifest replication count, seed start and sample sizes.")
        expected_seeds = set(range(config["seed_start"], config["seed_start"] + config["n_sims"]))
        if set(records.L) != set(config["l_values"]):
            raise ValueError("CDF paper records do not cover the manifest sample sizes.")
        for size, group in records.groupby("L"):
            if len(group) != config["n_sims"] or set(group.seed) != expected_seeds:
                raise ValueError(f"CDF paper records do not cover the manifest seed grid at L={size}.")
        stats, tails = cdf_paper_statistics(records, manifest["references"])
        for frame, name in ((stats, "cdf_completion_statistics.csv"), (tails, "cdf_tail_mass_statistics.csv")):
            path = output / name
            frame.to_csv(path, index=False)
            artifact(path)
        for extension in ("pdf", "png"):
            path = cdf / f"counterfactual_five_methods_paper.{extension}"
            if path.is_file():
                production_design = (
                    config["n_sims"] == 10000
                    and config["seed_start"] == 1
                    and set(config["l_values"]) == {500, 1250, 2500, 5000, 12500, 25000}
                )
                tag = "10000_20261121" if production_design else "validation"
                artifact(path, f"figures/simulations/counterfactual_five_methods_{tag}.{extension}")
            elif require_paper_figures:
                raise FileNotFoundError(f"Missing required paper figure: {path}")
    if not inputs:
        raise ValueError("Select density and/or CDF inputs for paper reporting.")
    audit = root / "numerical_audit" / "grid_audit.json"
    if audit.exists() and cdf_study_dir is not None:
        audit_manifest = json.loads(audit.read_text())
        comparisons = audit.with_name("grid_comparisons.csv")
        if (
            not audit_manifest.get("complete")
            or audit_manifest.get("summary_sha256") != _sha256(Path(cdf_study_dir) / "counterfactual_summary.csv")
            or not comparisons.exists()
            or audit_manifest.get("comparisons_sha256") != _sha256(comparisons)
        ):
            raise ValueError("Numerical audit is incomplete or does not match the current CDF summary/comparisons.")
        artifact(comparisons)
        artifact(audit)
    manifest = {
        "schema_version": 1,
        "inputs": inputs,
        "artifacts": artifacts,
        "analysis_provenance": implementation_provenance(),
        "density_L": density_l if include_density else None,
        "includes_density": include_density,
        "includes_cdf": cdf_study_dir is not None,
        "cdf_config": config if cdf_study_dir is not None else None,
        "tail_error_definition": "Trapezoidal integral of saved pointwise MSE times true density, with interpolated cutoffs.",
        "cdf_sample": "Finite estimates for all five methods and all three compositions.",
    }
    path = output / "paper_output_manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return path


def main():
    """CLI for rebuilding paper artifacts directly from saved analysis tables."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis_root", type=Path)
    parser.add_argument("--cdf-only", action="store_true")
    parser.add_argument("--density-only", action="store_true")
    parser.add_argument("--density-l", type=int, default=5000)
    parser.add_argument("--require-paper-figures", action="store_true")
    args = parser.parse_args()
    if args.cdf_only and args.density_only:
        parser.error("Choose at most one of --cdf-only and --density-only.")
    print(
        build_paper_report(
            args.analysis_root,
            include_density=not args.cdf_only,
            cdf_study_dir=None if args.density_only else args.analysis_root / "counterfactuals" / "cdf_study",
            density_l=args.density_l,
            require_paper_figures=args.require_paper_figures,
        )
    )


if __name__ == "__main__":
    main()
