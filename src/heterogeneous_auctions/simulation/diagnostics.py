"""CSV-driven plotting helpers for simulation outputs."""

from __future__ import annotations

import json
from pathlib import Path
import textwrap

import numpy as np
import pandas as pd

from heterogeneous_auctions.paths import STYLE_MPLSTYLE_PATH
from heterogeneous_auctions.plot_contract import PLOT_AXIS_CONTRACT

from .scenario_metrics import COUNTERFACTUAL_ESTIMATE_COLUMNS, COUNTERFACTUAL_REVENUE_COLUMNS


def _read_table(table: pd.DataFrame | Path | str) -> pd.DataFrame:
    if isinstance(table, pd.DataFrame):
        return table.copy()
    return pd.read_csv(Path(table))


_MPL_STYLE_APPLIED = False
_STANDARD_FIGSIZE = (10.0, 6.0)
_STANDARD_DPI = 180


def _get_pyplot():
    """Load pyplot with the non-interactive backend and project style."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    global _MPL_STYLE_APPLIED
    if not _MPL_STYLE_APPLIED and STYLE_MPLSTYLE_PATH.exists():
        plt.style.use(str(STYLE_MPLSTYLE_PATH))
        _MPL_STYLE_APPLIED = True
    return plt


def _save_figure(fig, out_path: Path, *, top: float = 0.96) -> None:
    """Save every diagnostic on the same 1800 x 1080 pixel canvas."""
    fig.subplots_adjust(left=0.12, right=0.96, bottom=0.13, top=float(top))
    fig.savefig(
        out_path,
        dpi=_STANDARD_DPI,
        bbox_inches=None,
        pad_inches=0.0,
    )


def _counterfactual_design_note(configuration: dict | None, scenario_id: str,
                                bandwidth_scalar: float, *, normalized: bool) -> str:
    """Describe the recorded design without inferring it from a scenario name."""
    if not configuration:
        return ""
    cfg = configuration
    notes = []
    bounds = cfg.get("fixed_bid_intervals", {}).get(scenario_id)
    if bounds is not None:
        notes.append(f"Fixed bid interval B1 = [{bounds[0]:.6f}, {bounds[1]:.6f}].")
        anchors = cfg.get("spa_design_value_bounds" if scenario_id.endswith("_spa")
                          else "density_design_value_bounds")
        if anchors is not None:
            notes[-1] += (f" Value anchors [{anchors[0]:g}, {anchors[1]:g}] mapped through known DGP bidding functions.")
        if cfg.get("bid_interval_selection"):
            notes.append(str(cfg["bid_interval_selection"]))
    notes.append("Each draw uses B1 intersected with [min winning bid + h_r, max winning bid - h_r].")
    if cfg.get("kernel") == "triweight":
        notes[-1] += f" Triweight KDE; bandwidth multiplier c = {bandwidth_scalar:g}."
    notes.append("Bandwidth rule: h = c × 1.06 s n^(-1/5); pooled winning bids for h_r, retained type-specific pseudo-values for h_f.")
    cf = cfg.get("counterfactual_config", {})
    interior = cf.get("interior_inference_region")
    if interior is not None:
        notes.append(f"SPA value attachment points [{interior[0]:g}, {interior[1]:g}] are fixed; both mapped reliability intervals must contain them.")
    if normalized:
        passes = cf.get("normalization_smoothing_passes")
        grid, size = cfg.get("value_grid"), cfg.get("grid_size")
        preparation = []
        if passes is not None:
            preparation.append(f"Normalized PDFs: {passes} smoothing pass(es) with weights (1,2,3,2,1)/9")
        if grid is not None and size is not None and int(size) > 1:
            spacing = (float(grid[1]) - float(grid[0])) / (int(size) - 1)
            preparation.append(f"grid spacing {spacing:.5f}, five-point span {4 * spacing:.5f} in value units")
        q = cf.get("normalization_quantile_trim")
        if q is not None:
            preparation.append(f"intersection of type-specific {100 * q:g}–{100 * (1 - q):g} percentile intervals, selected per draw")
        if preparation:
            notes.append("; ".join(preparation) + ".")
    return "\n".join(textwrap.fill(note, width=142) for note in notes)


def _append_design_footnote(fig, note: str) -> None:
    """Extend the canvas below the figure, preserving plot and text sizes."""
    if not note:
        return
    width, height = fig.get_size_inches()
    extra = .14 * (len(note.splitlines()) + 1)
    fig.set_size_inches(width, height + extra)
    for ax in fig.axes:
        box = ax.get_position()
        ax.set_position([box.x0, (box.y0 * height + extra) / (height + extra),
                         box.width, box.height * height / (height + extra)])
    for item in fig.texts:
        x, y = item.get_position()
        item.set_position((x, (y * height + extra) / (height + extra)))
    fig.text(.5, .06 / (height + extra), note, ha="center", va="bottom", fontsize=8.2)


def _median_finite_column(table: pd.DataFrame, column: str) -> float:
    if column not in table.columns:
        return np.nan
    values = pd.to_numeric(table[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
    return float(values.median())


def _trim_line_values(table: pd.DataFrame) -> tuple[float, float]:
    low = _median_finite_column(table, "median_trim_pseudo_low_padded")
    high = _median_finite_column(table, "median_trim_pseudo_high_padded")
    if not np.isfinite(low):
        low = _median_finite_column(table, "median_trim_pseudo_low_raw")
    if not np.isfinite(high):
        high = _median_finite_column(table, "median_trim_pseudo_high_raw")
    return float(low), float(high)


def _add_trim_lines(ax, low: float, high: float) -> None:
    if np.isfinite(low):
        ax.axvline(float(low), color="black", linestyle="--", linewidth=1.3, label="_nolegend_")
    if np.isfinite(high):
        ax.axvline(float(high), color="dimgray", linestyle="--", linewidth=1.3, label="_nolegend_")


_COUNTERFACTUAL_MASS_MODES = ("normalize", "pessimistic", "optimistic")
_COUNTERFACTUAL_MODE_STYLE = {
    "normalize": {"label": "normalize", "color": "navy", "linestyle": "-", "marker": "o"},
    "pessimistic": {"label": "pessimistic", "color": "darkorange", "linestyle": "--", "marker": "s"},
    "optimistic": {"label": "optimistic", "color": "teal", "linestyle": "-.", "marker": "^"},
}
_COUNTERFACTUAL_DENSITY_Y_LIMITS = (0.0, 1.0)


def _validate_counterfactual_summary(summary_df: pd.DataFrame) -> None:
    # New provenance fields are optional when rendering historical saved runs.
    required = {"scenario_id", "L", "bandwidth_scalar", "mechanism", "mass_completion",
                "estimated_metric", "estimated_mean", "estimated_p5", "estimated_p95", "true_value"}
    missing = sorted(required.difference(summary_df.columns))
    if missing:
        raise ValueError(f"Counterfactual summary is missing columns: {', '.join(missing)}")
    row_identity = ["scenario_id", "L", "bandwidth_scalar", "mechanism", "mass_completion"]
    if summary_df.duplicated(row_identity).any():
        raise ValueError("Counterfactual summary must contain one row per setting, mechanism, and mass mode.")


def _available_counterfactual_modes(counterfactual_df: pd.DataFrame, mechanism: str) -> list[str]:
    rows = counterfactual_df[counterfactual_df["mechanism"] == mechanism]
    return [
        mode
        for mode in _COUNTERFACTUAL_MASS_MODES
        if np.any(
            np.isfinite(
                rows.loc[rows["mass_completion"] == mode, "estimated_mean"].to_numpy(dtype=float)
            )
        )
    ]


def _percentile_error_lengths(rows: pd.DataFrame) -> np.ndarray:
    means = rows["estimated_mean"].to_numpy(dtype=float)
    p5 = rows["estimated_p5"].to_numpy(dtype=float)
    p95 = rows["estimated_p95"].to_numpy(dtype=float)
    lower = np.where(np.isfinite(means) & np.isfinite(p5), np.maximum(means - p5, 0.0), np.nan)
    upper = np.where(np.isfinite(means) & np.isfinite(p95), np.maximum(p95 - means, 0.0), np.nan)
    return np.vstack([lower, upper])


def _metric_plot_limits(
    *,
    mse_y_max: float | None = None,
    variance_y_max: float | None = None,
) -> dict[str, tuple[float, float]]:
    limits = {
        "mse": PLOT_AXIS_CONTRACT["pointwise_mse_y"],
        "bias": PLOT_AXIS_CONTRACT["pointwise_bias_y"],
        "variance": PLOT_AXIS_CONTRACT["pointwise_variance_y"],
    }
    if mse_y_max is not None:
        limits["mse"] = (limits["mse"][0], float(mse_y_max))
    if variance_y_max is not None:
        limits["variance"] = (limits["variance"][0], float(variance_y_max))
    return limits


def _plot_pointwise_metrics_for_setting(
    pointwise_df: pd.DataFrame,
    scenario_id: str,
    type_label: str,
    bandwidth_scalar: float,
    output_dir: Path,
    x_min: float = 0.0,
    x_max: float = 2.5,
    y_limits: dict[str, tuple[float, float] | None] | None = None,
) -> list[Path]:
    plt = _get_pyplot()

    mask = (
        (pointwise_df["scenario_id"] == scenario_id)
        & (pointwise_df["type_label"] == type_label)
        & np.isclose(
            pointwise_df["bandwidth_scalar"].to_numpy(dtype=float),
            float(bandwidth_scalar),
        )
    )
    subset = pointwise_df[mask].copy()
    if subset.empty:
        raise ValueError(
            f"No pointwise rows for scenario_id={scenario_id}, type_label={type_label}, "
            f"bandwidth_scalar={bandwidth_scalar}."
        )

    metric_specs = [
        ("mse", "Density MSE", "tab:blue"),
        ("bias", "Density bias", "tab:orange"),
        ("variance", "Density variance", "tab:green"),
    ]

    out_paths: list[Path] = []
    l_values = sorted(int(v) for v in subset["L"].dropna().unique().tolist())
    slug = scenario_id if type_label == "overall" else f"{scenario_id}_{type_label}"
    for l_val in l_values:
        part = subset[subset["L"] == int(l_val)].sort_values("pseudo_value")
        if part.empty:
            continue
        x = part["pseudo_value"].to_numpy(dtype=float)
        trim_low, trim_high = _trim_line_values(part)
        for metric_col, y_label, color in metric_specs:
            fig, ax = plt.subplots(figsize=_STANDARD_FIGSIZE)
            ax.plot(x, part[metric_col].to_numpy(dtype=float), linewidth=1.8, color=color)
            if metric_col != "mse":
                _add_trim_lines(ax, trim_low, trim_high)
            ax.set_xlabel("(Pseudo) Valuation")
            ax.set_ylabel(y_label)
            ax.set_xlim(float(x_min), float(x_max))
            if y_limits is not None and y_limits.get(metric_col) is not None:
                ax.set_ylim(*y_limits[metric_col])

            out_path = output_dir / (
                f"pointwise_{metric_col}_{slug}_L{int(l_val)}_bw{float(bandwidth_scalar):g}.png"
            )
            _save_figure(fig, out_path)
            plt.close(fig)
            out_paths.append(out_path)
    if len(l_values) > 1:
        sample_size_colors = ("#0072b2", "#009e73", "#e69f00", "#7b6caa", "#d55e00", "#56b4e9")
        for metric_col, y_label, _ in metric_specs:
            fig, ax = plt.subplots(figsize=_STANDARD_FIGSIZE)
            for index, l_val in enumerate(l_values):
                part = subset[subset["L"] == l_val].sort_values("pseudo_value")
                ax.plot(part["pseudo_value"], part[metric_col], linewidth=1.8,
                        color=sample_size_colors[index % len(sample_size_colors)],
                        linestyle=("-", "--", "-.", ":")[(index // len(sample_size_colors)) % 4],
                        label=f"L = {l_val:,}")
            if metric_col != "mse":
                _add_trim_lines(ax, *_trim_line_values(subset))
            ax.set_xlabel("(Pseudo) Valuation")
            ax.set_ylabel(y_label)
            ax.set_xlim(float(x_min), float(x_max))
            if y_limits is not None and y_limits.get(metric_col) is not None:
                ax.set_ylim(*y_limits[metric_col])
            ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(.60, 1.0))
            out_path = output_dir / f"pointwise_{metric_col}_by_L_{slug}_bw{bandwidth_scalar:g}.png"
            _save_figure(fig, out_path)
            plt.close(fig)
            out_paths.append(out_path)
    return out_paths


def _plot_density_for_setting(
    density_df: pd.DataFrame,
    scenario_id: str,
    type_label: str,
    bandwidth_scalar: float,
    output_dir: Path,
    x_min: float = 0.0,
    x_max: float = 2.6,
    include_mean_density: bool = False,
    y_limits: tuple[float, float] | None = None,
) -> list[Path]:
    plt = _get_pyplot()

    mask = (
        (density_df["scenario_id"] == scenario_id)
        & (density_df["type_label"] == type_label)
        & np.isclose(
            density_df["bandwidth_scalar"].to_numpy(dtype=float),
            float(bandwidth_scalar),
        )
    )
    subset = density_df[mask].copy()
    if subset.empty:
        raise ValueError(
            f"No density rows for scenario_id={scenario_id}, type_label={type_label}, "
            f"bandwidth_scalar={bandwidth_scalar}."
        )

    out_paths: list[Path] = []
    l_values = sorted(int(v) for v in subset["L"].dropna().unique().tolist())
    slug = scenario_id if type_label == "overall" else f"{scenario_id}_{type_label}"
    for l_val in l_values:
        part = subset[subset["L"] == int(l_val)].sort_values("pseudo_value")
        if part.empty:
            continue
        x = part["pseudo_value"].to_numpy(dtype=float)
        trim_low, trim_high = _trim_line_values(part)
        p5 = part["density_p5"].to_numpy(dtype=float)
        p95 = part["density_p95"].to_numpy(dtype=float)
        median = part["density_median"].to_numpy(dtype=float)
        mean = part["density_mean"].to_numpy(dtype=float)
        true = part["true_density"].to_numpy(dtype=float)

        fig, ax = plt.subplots(figsize=_STANDARD_FIGSIZE)
        ax.fill_between(x, p5, p95, alpha=0.2, color="steelblue", label="P5-P95")
        ax.plot(x, median, color="navy", linewidth=2.0, label="Median estimate")
        if include_mean_density:
            ax.plot(x, mean, color="darkorange", linewidth=1.8, linestyle="--", label="Mean estimate")
        if np.any(np.isfinite(true)):
            ax.plot(x, true, color="firebrick", linewidth=1.8, label="True density")
        _add_trim_lines(ax, trim_low, trim_high)
        ax.set_xlim(float(x_min), float(x_max))
        if y_limits is not None:
            ax.set_ylim(*y_limits)
        ax.set_xlabel("(Pseudo) Valuation")
        ax.set_ylabel("Density")
        ax.legend()

        out_path = output_dir / f"density_{slug}_L{int(l_val)}_bw{float(bandwidth_scalar):g}.png"
        _save_figure(fig, out_path)
        plt.close(fig)
        out_paths.append(out_path)
    return out_paths


def _scenario_type_bandwidth_keys(table: pd.DataFrame) -> list[tuple[str, str, float]]:
    required = {"scenario_id", "type_label", "bandwidth_scalar"}
    missing = required.difference(set(table.columns))
    if missing:
        raise ValueError(f"table missing required columns: {sorted(missing)}")
    keys_df = (
        table[["scenario_id", "type_label", "bandwidth_scalar"]]
        .dropna(subset=["scenario_id", "type_label", "bandwidth_scalar"])
        .drop_duplicates()
        .sort_values(["scenario_id", "type_label", "bandwidth_scalar"])
    )
    keys: list[tuple[str, str, float]] = []
    for row in keys_df.itertuples(index=False):
        keys.append((str(row.scenario_id), str(row.type_label), float(row.bandwidth_scalar)))
    return keys


def plot_weighted_metrics_by_bandwidth(
    summary_table: pd.DataFrame | Path | str,
    output_dir: Path | str = Path("outputs/analysis/MSE_bandwidth_plots"),
) -> list[Path]:
    plt = _get_pyplot()

    summary_df = _read_table(summary_table)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if "bandwidth_scalar" not in summary_df.columns:
        raise ValueError("summary_df must contain column 'bandwidth_scalar'.")
    metric_specs = [
        ("mse", "weighted_mean_mse", "Weighted density MSE", True),
        ("bias", "weighted_mean_bias", "Weighted Bias", False),
        ("variance", "weighted_mean_variance", "Weighted Variance", True),
    ]
    available_specs = [spec for spec in metric_specs if spec[1] in summary_df.columns]
    if not available_specs:
        raise ValueError(
            "summary_df must contain at least one of: "
            "'weighted_mean_mse', 'weighted_mean_bias', 'weighted_mean_variance'."
        )

    global_limits_by_metric = {
        "mse": PLOT_AXIS_CONTRACT["weighted_mse_y"],
        "bias": PLOT_AXIS_CONTRACT["weighted_bias_y"],
        "variance": PLOT_AXIS_CONTRACT["weighted_variance_y"],
    }
    global_x_limits = PLOT_AXIS_CONTRACT["bandwidth_x"]

    out_paths: list[Path] = []
    for (scenario_id, type_label), part in summary_df.groupby(["scenario_id", "type_label"], sort=True):
        slug = str(scenario_id) if str(type_label) == "overall" else f"{scenario_id}_{type_label}"

        for metric_key, column, label, _nonnegative in available_specs:
            fig, ax = plt.subplots(figsize=_STANDARD_FIGSIZE)
            if "L" in part.columns:
                grouped = sorted(part.groupby("L", sort=True), key=lambda item: int(item[0]))
            else:
                grouped = [(None, part)]
            for l_value, curve in grouped:
                curve = curve.sort_values("bandwidth_scalar")
                label_l = None if l_value is None else f"L={int(l_value)}"
                ax.plot(
                    curve["bandwidth_scalar"].to_numpy(dtype=float),
                    curve[column].to_numpy(dtype=float),
                    marker="o",
                    linewidth=1.8,
                    label=label_l,
                )
            ax.set_xscale("log")
            if global_x_limits is not None:
                ax.set_xlim(*global_x_limits)
            ax.set_xlabel("Bandwidth Scalar (log scale)")
            ax.set_ylabel(label)
            limits = global_limits_by_metric.get(metric_key)
            if limits is not None:
                ax.set_ylim(*limits)
            if "L" in part.columns:
                ax.legend(ncol=2)

            out_name = f"weighted_{metric_key}_by_bandwidth_{slug}.png"
            out_path = output_dir / out_name
            _save_figure(fig, out_path)
            plt.close(fig)
            out_paths.append(out_path)

    return out_paths


def plot_pointwise_metrics_by_bandwidth(
    pointwise_table: pd.DataFrame | Path | str,
    output_dir: Path | str = Path("outputs/analysis/MSE_pseudoval_plots"),
    *,
    l_values: list[int] | None = None,
    x_min: float = PLOT_AXIS_CONTRACT["pointwise_x"][0],
    x_max: float = PLOT_AXIS_CONTRACT["pointwise_x"][1],
    mse_y_max: float | None = None,
    variance_y_max: float | None = None,
) -> list[Path]:
    plt = _get_pyplot()

    pointwise_df = _read_table(pointwise_table)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    required = {"scenario_id", "type_label", "L", "bandwidth_scalar", "pseudo_value"}
    missing = required.difference(set(pointwise_df.columns))
    if missing:
        raise ValueError(f"pointwise_df missing required columns: {sorted(missing)}")

    if l_values is None:
        l_values = sorted(int(v) for v in pointwise_df["L"].dropna().unique().tolist())
    else:
        l_values = [int(v) for v in l_values]
    if not l_values:
        raise ValueError("No L values available for pointwise-by-bandwidth plots.")

    metrics = ("mse", "bias", "variance")
    metric_labels = {"mse": "Density MSE", "bias": "Density bias", "variance": "Density variance"}

    y_limits = _metric_plot_limits(
        mse_y_max=mse_y_max,
        variance_y_max=variance_y_max,
    )

    out_paths: list[Path] = []
    for l_val in [int(v) for v in l_values]:
        subset_l = pointwise_df[pointwise_df["L"] == int(l_val)].copy()
        if subset_l.empty:
            continue

        for (scenario_id, type_label), part_st in subset_l.groupby(["scenario_id", "type_label"], sort=True):
            slug = str(scenario_id) if str(type_label) == "overall" else f"{scenario_id}_{type_label}"
            bandwidth_values = sorted(float(v) for v in part_st["bandwidth_scalar"].dropna().unique().tolist())
            if len(bandwidth_values) < 2:
                print(
                    f"Note: only one bandwidth scalar available for {scenario_id}/{type_label}, L={int(l_val)}. "
                    "Use multiple values in BANDWIDTH_FACTORS to compare curves."
                )

            for metric in metrics:
                fig, ax = plt.subplots(figsize=_STANDARD_FIGSIZE)
                for bw in bandwidth_values:
                    sub = part_st[np.isclose(part_st["bandwidth_scalar"].to_numpy(dtype=float), float(bw))].sort_values(
                        "pseudo_value"
                    )
                    if sub.empty:
                        continue
                    ax.plot(
                        sub["pseudo_value"].to_numpy(dtype=float),
                        sub[metric].to_numpy(dtype=float),
                        linewidth=1.8,
                        label=f"c = {float(bw):g}",
                    )
                if metric != "mse":
                    _add_trim_lines(ax, *_trim_line_values(part_st))

                ax.set_xlim(float(x_min), float(x_max))
                if y_limits.get(metric) is not None:
                    ax.set_ylim(*y_limits[metric])
                ax.set_xlabel("(Pseudo) Valuation")
                ax.set_ylabel(metric_labels[metric])
                ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(.60, 1.0))

                out_path = output_dir / f"pointwise_{metric}_by_bandwidth_{slug}_L{int(l_val)}.png"
                _save_figure(fig, out_path)
                plt.close(fig)
                out_paths.append(out_path)

    return out_paths


def _plot_counterfactual_spa_by_sample_size(
    counterfactual_df: pd.DataFrame,
    output_dir: Path,
    *,
    y_limits: tuple[float, float] | None = None,
) -> list[Path]:
    if counterfactual_df.empty:
        return []

    plt = _get_pyplot()
    out_paths: list[Path] = []
    x_limits = PLOT_AXIS_CONTRACT["counterfactual_sample_size_x"]
    keys = counterfactual_df[["scenario_id", "bandwidth_scalar"]].drop_duplicates()
    for row in keys.itertuples(index=False):
        scenario_id = str(row.scenario_id)
        bw = float(row.bandwidth_scalar)
        part = counterfactual_df[
            (counterfactual_df["scenario_id"] == scenario_id)
            & np.isclose(counterfactual_df["bandwidth_scalar"].to_numpy(dtype=float), bw)
        ]
        spa = part[part["mechanism"] == "switch_to_spa"]
        modes = _available_counterfactual_modes(spa, "switch_to_spa")
        if not modes:
            continue

        fig, ax = plt.subplots(figsize=_STANDARD_FIGSIZE)
        for mode in modes:
            style = _COUNTERFACTUAL_MODE_STYLE[mode]
            rows = spa[spa["mass_completion"] == mode].sort_values("L")
            ax.plot(
                rows["L"].to_numpy(dtype=float),
                rows["estimated_mean"].to_numpy(dtype=float),
                marker=style["marker"],
                linewidth=1.8,
                linestyle=style["linestyle"],
                color=style["color"],
                label=f"Estimated SPA ({style['label']})",
            )
        truth = spa.groupby("L", as_index=False)["true_value"].first().sort_values("L")
        if np.any(np.isfinite(truth["true_value"].to_numpy(dtype=float))):
            ax.plot(
                truth["L"].to_numpy(dtype=float),
                truth["true_value"].to_numpy(dtype=float),
                marker="s",
                linewidth=1.8,
                linestyle="--",
                color="firebrick",
                label="True SPA counterfactual",
            )
        baseline = part[part["mechanism"] == "baseline_fpa_observed"].sort_values("L")
        if np.any(np.isfinite(baseline["true_value"].to_numpy(dtype=float))):
            ax.plot(
                baseline["L"].to_numpy(dtype=float),
                baseline["true_value"].to_numpy(dtype=float),
                marker="^",
                linewidth=1.6,
                linestyle=":",
                color="dimgray",
                label="True baseline FPA",
            )
        ax.set_xlabel("Sample size L")
        ax.set_ylabel("Revenue")
        if x_limits is not None:
            ax.set_xlim(*x_limits)
        if y_limits is not None:
            ax.set_ylim(*y_limits)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=16)

        out_path = output_dir / f"counterfactual_spa_{scenario_id}_bw{bw:g}.png"
        _save_figure(fig, out_path)
        plt.close(fig)
        out_paths.append(out_path)
    return out_paths


def _plot_counterfactual_grouped_bars(
    counterfactual_df: pd.DataFrame,
    output_dir: Path,
    *,
    mechanism: str,
    y_limits: tuple[float, float] | None = None,
) -> list[Path]:
    if counterfactual_df.empty:
        return []

    if mechanism == "t1":
        mechanism_name = "add_one_type1"
        file_tag = "add_t1"
    elif mechanism == "t2":
        mechanism_name = "add_one_type2"
        file_tag = "add_t2"
    else:
        raise ValueError(f"Unsupported mechanism '{mechanism}'.")

    plt = _get_pyplot()
    out_paths: list[Path] = []
    keys = counterfactual_df[["scenario_id", "bandwidth_scalar"]].drop_duplicates()
    for row in keys.itertuples(index=False):
        scenario_id = str(row.scenario_id)
        bw = float(row.bandwidth_scalar)
        part = counterfactual_df[
            (counterfactual_df["scenario_id"] == scenario_id)
            & np.isclose(counterfactual_df["bandwidth_scalar"].to_numpy(dtype=float), bw)
            & (counterfactual_df["mechanism"] == mechanism_name)
        ]
        modes = _available_counterfactual_modes(part, mechanism_name)
        if not modes:
            continue

        l_values = sorted(part["L"].astype(int).unique().tolist())
        x_labels = [str(value) for value in l_values]
        x = np.arange(len(x_labels), dtype=float)
        truth = part.groupby("L")["true_value"].first().reindex(l_values)
        y_true = truth.to_numpy(dtype=float)

        n_series = 1 + len(modes)
        group_width = 0.86
        bar_width = group_width / float(max(n_series, 1))
        offsets = (np.arange(n_series, dtype=float) - (n_series - 1) / 2.0) * bar_width
        true_plot = np.where(np.isfinite(y_true), y_true, 0.0)

        fig, ax = plt.subplots(figsize=_STANDARD_FIGSIZE)
        ax.bar(
            x + offsets[0],
            true_plot,
            bar_width,
            color="firebrick",
            alpha=0.75,
            label="True counterfactual",
        )
        for idx, mode in enumerate(modes, start=1):
            style = _COUNTERFACTUAL_MODE_STYLE[mode]
            rows = part[part["mass_completion"] == mode].set_index("L").reindex(l_values)
            y_est = rows["estimated_mean"].to_numpy(dtype=float)
            est_plot = np.where(np.isfinite(y_est), y_est, 0.0)
            percentile_errors = _percentile_error_lengths(rows)
            ax.bar(
                x + offsets[idx],
                est_plot,
                bar_width,
                yerr=percentile_errors,
                capsize=3.0,
                color=style["color"],
                alpha=0.85,
                label=f"Estimated ({style['label']})",
                error_kw={"elinewidth": 1.0, "capthick": 1.0},
            )
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels)
        ax.set_xlabel("Sample size L")
        ax.set_ylabel("Revenue")
        if y_limits is not None:
            ax.set_ylim(*y_limits)
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(fontsize=16)

        out_path = output_dir / f"counterfactual_{file_tag}_{scenario_id}_bw{bw:g}.png"
        _save_figure(fig, out_path)
        plt.close(fig)
        out_paths.append(out_path)
    return out_paths


def _plot_counterfactual_all_mechanisms(
    counterfactual_df: pd.DataFrame,
    output_dir: Path,
    *,
    preferred_l_values: tuple[int, ...] = (500, 1000, 2000, 4000),
    y_limits: tuple[float, float] | None = None,
) -> list[Path]:
    if counterfactual_df.empty:
        return []

    plt = _get_pyplot()

    mechanisms = [
        ("Switch to SPA", "switch_to_spa"),
        ("Add one type 1 bidder", "add_one_type1"),
        ("Add one type 2 bidder", "add_one_type2"),
    ]

    out_paths: list[Path] = []
    keys = (
        counterfactual_df[["scenario_id", "bandwidth_scalar"]]
        .drop_duplicates()
        .sort_values(["scenario_id", "bandwidth_scalar"])
    )
    for row in keys.itertuples(index=False):
        scenario_id = str(row.scenario_id)
        bw = float(row.bandwidth_scalar)
        part = counterfactual_df[
            (counterfactual_df["scenario_id"] == scenario_id)
            & np.isclose(counterfactual_df["bandwidth_scalar"].to_numpy(dtype=float), bw)
        ].sort_values("L")
        if part.empty:
            continue

        counterfactual_rows = part[part["mechanism"].isin([name for _, name in mechanisms])]
        numeric_truth = pd.to_numeric(part["true_value"], errors="coerce")
        truth_rows = part[np.isfinite(numeric_truth)].copy()
        truth_rows["true_value"] = numeric_truth[np.isfinite(numeric_truth)]
        truth_by_mechanism = truth_rows.drop_duplicates("mechanism").set_index("mechanism")["true_value"]
        modes = [
            mode
            for mode in _COUNTERFACTUAL_MASS_MODES
            if np.any(
                np.isfinite(
                    counterfactual_rows.loc[
                        counterfactual_rows["mass_completion"] == mode,
                        "estimated_mean",
                    ].to_numpy(dtype=float)
                )
            )
        ]
        if not modes:
            continue

        available_l = sorted(counterfactual_rows["L"].astype(int).unique().tolist())
        if not available_l:
            continue

        preferred = [int(v) for v in preferred_l_values]
        if all(v in available_l for v in preferred):
            l_values = preferred
        else:
            l_values = available_l[:4]

        for mode in modes:
            mechanism_labels = [label for label, _ in mechanisms]
            true_values: list[float] = []
            estimated_by_l: dict[int, list[float]] = {l_value: [] for l_value in l_values}
            p5_by_l: dict[int, list[float]] = {l_value: [] for l_value in l_values}
            p95_by_l: dict[int, list[float]] = {l_value: [] for l_value in l_values}

            has_finite_value = False
            for _, mechanism in mechanisms:
                mechanism_rows = counterfactual_rows[counterfactual_rows["mechanism"] == mechanism]
                true_val = float(truth_by_mechanism.get(mechanism, np.nan))
                true_values.append(float(true_val))
                has_finite_value |= np.isfinite(true_val)

                for l_value in l_values:
                    rows = mechanism_rows[
                        (mechanism_rows["mass_completion"] == mode)
                        & (mechanism_rows["L"].astype(int) == l_value)
                    ]
                    if rows.empty:
                        est_val = np.nan
                        p5_val = np.nan
                        p95_val = np.nan
                    else:
                        estimate = rows.iloc[0]
                        est_val = float(estimate["estimated_mean"])
                        p5_val = float(estimate["estimated_p5"])
                        p95_val = float(estimate["estimated_p95"])
                    estimated_by_l[l_value].append(est_val)
                    p5_by_l[l_value].append(p5_val)
                    p95_by_l[l_value].append(p95_val)
                    has_finite_value |= np.isfinite(est_val)

            if not has_finite_value:
                continue

            baseline_fpa_true = float(truth_by_mechanism.get("baseline_fpa_observed", np.nan))

            x = np.arange(len(mechanisms), dtype=float)
            n_series = 1 + len(l_values)
            group_width = 0.86
            bar_width = group_width / float(max(n_series, 1))
            offsets = (np.arange(n_series, dtype=float) - (n_series - 1) / 2.0) * bar_width

            fig, ax = plt.subplots(figsize=_STANDARD_FIGSIZE)
            ax.bar(
                x + offsets[0],
                np.asarray(true_values, dtype=float),
                bar_width,
                color="#c44e52",
                alpha=0.82,
                label="True counterfactual",
            )

            bar_colors = ["#4c72b0", "#55a868", "#8172b2", "#ccb974"]
            for idx, l_value in enumerate(l_values, start=1):
                est_arr = np.asarray(estimated_by_l[l_value], dtype=float)
                p5_arr = np.asarray(p5_by_l[l_value], dtype=float)
                p95_arr = np.asarray(p95_by_l[l_value], dtype=float)
                percentile_errors = np.vstack(
                    [np.maximum(est_arr - p5_arr, 0.0), np.maximum(p95_arr - est_arr, 0.0)]
                )
                percentile_errors[:, ~np.isfinite(est_arr) | ~np.isfinite(p5_arr) | ~np.isfinite(p95_arr)] = np.nan
                ax.bar(
                    x + offsets[idx],
                    est_arr,
                    bar_width,
                    yerr=percentile_errors,
                    capsize=3.0,
                    color=bar_colors[(idx - 1) % len(bar_colors)],
                    alpha=0.85,
                    label=f"L={int(l_value)}",
                    error_kw={"elinewidth": 1.0, "capthick": 1.0},
                )

            if np.isfinite(baseline_fpa_true):
                ax.axhline(
                    float(baseline_fpa_true),
                    linestyle="--",
                    linewidth=1.5,
                    color="dimgray",
                    label="True baseline FPA",
                )

            ax.set_xticks(x)
            ax.set_xticklabels(mechanism_labels)
            ax.set_xlim(-0.6, len(mechanisms) - 0.4)
            ax.set_xlabel("Counterfactual scenario")
            ax.set_ylabel("Revenue")
            if y_limits is not None:
                ax.set_ylim(*y_limits)
            ax.grid(True, axis="y", alpha=0.25)
            ax.legend(fontsize=16, ncol=3)

            mode_suffix = "" if mode == "normalize" else f"_mass_{mode}"
            out_path = output_dir / f"counterfactual_all_mechanisms_{scenario_id}_bw{bw:g}{mode_suffix}.png"
            _save_figure(fig, out_path)
            plt.close(fig)
            out_paths.append(out_path)
    return out_paths


_COUNTERFACTUAL_DISTRIBUTION_MECHANISMS = (
    ("spa", "switch_to_spa", "SPA"),
    ("add_t1", "add_one_type1", "Add Type 1"),
    ("add_t2", "add_one_type2", "Add Type 2"),
)


def _distribution_zoom(values: np.ndarray) -> tuple[float, float]:
    """Return a robust common range that reveals the interior sampling distribution."""
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    positive = finite[finite > 1e-10]
    focus = positive if positive.size >= 20 else finite
    if not focus.size:
        return 0.0, 1.0
    low, high = np.percentile(focus, [5, 95])
    if low == high:
        padding = max(abs(float(low)) * 0.05, 1e-3)
    else:
        padding = 0.10 * float(high - low)
    return float(low - padding), float(high + padding)


def _plot_spa_completion_distribution_overlays(
    estimates: pd.DataFrame,
    summary: pd.DataFrame,
    output_dir: Path,
    run_configuration: dict | None = None,
) -> list[Path]:
    """Overlay pessimistic and optimistic SPA completion distributions."""
    if estimates.empty:
        return []

    plt = _get_pyplot()
    spa = estimates[estimates["mechanism"] == "switch_to_spa"]
    keys = (
        spa[["scenario_id", "L", "bandwidth_scalar"]]
        .dropna()
        .drop_duplicates()
        .sort_values(["scenario_id", "L", "bandwidth_scalar"])
    )
    paths: list[Path] = []
    styles = {
        "pessimistic": {"label": "Pessimistic", "color": "#d62728"},
        "optimistic": {"label": "Optimistic", "color": "#1f77b4"},
    }

    for key in keys.itertuples(index=False):
        setting = spa[
            (spa["scenario_id"] == key.scenario_id)
            & (spa["L"].astype(int) == int(key.L))
            & np.isclose(spa["bandwidth_scalar"].to_numpy(dtype=float), float(key.bandwidth_scalar))
        ]
        values_by_mode: dict[str, np.ndarray] = {}
        totals_by_mode: dict[str, int] = {}
        for mode in styles:
            rows = setting[setting["mass_completion"] == mode]
            totals_by_mode[mode] = int(len(rows))
            values = pd.to_numeric(rows["estimated_revenue"], errors="coerce").to_numpy(dtype=float)
            values_by_mode[mode] = values[np.isfinite(values)]

        if any(values_by_mode[mode].size == 0 for mode in styles):
            continue

        truth_rows = summary[
            (summary["scenario_id"] == key.scenario_id)
            & (summary["L"].astype(int) == int(key.L))
            & np.isclose(summary["bandwidth_scalar"].to_numpy(dtype=float), float(key.bandwidth_scalar))
            & (summary["mechanism"] == "switch_to_spa")
        ]
        if "oracle_value" in truth_rows and truth_rows["oracle_value"].notna().any():
            truth_values = pd.to_numeric(truth_rows["oracle_value"], errors="coerce").to_numpy(dtype=float)
        else:
            if "reference_kind" in truth_rows and truth_rows["reference_kind"].notna().any():
                truth_rows = truth_rows[truth_rows["reference_kind"] == "full_support_oracle"]
            truth_values = pd.to_numeric(truth_rows["true_value"], errors="coerce").to_numpy(dtype=float)
        truth_values = truth_values[np.isfinite(truth_values)]
        oracle_spa = float(truth_values[0]) if truth_values.size else np.nan

        combined = np.concatenate([values_by_mode[mode] for mode in styles])
        range_values = combined if not np.isfinite(oracle_spa) else np.append(combined, oracle_spa)
        low = float(np.min(range_values))
        high = float(np.max(range_values))
        if low == high:
            padding = max(abs(low) * 0.05, 1e-3)
        else:
            padding = 0.04 * (high - low)
        low -= padding
        high += padding
        bins = np.linspace(low, high, 41)

        fig, ax = plt.subplots(figsize=_STANDARD_FIGSIZE)
        for mode, style in styles.items():
            values = values_by_mode[mode]
            valid_n = int(values.size)
            total_n = totals_by_mode[mode]
            ax.hist(
                values,
                bins=bins,
                weights=np.full(valid_n, 1.0 / valid_n),
                histtype="stepfilled",
                linewidth=1.2,
                edgecolor=style["color"],
                facecolor=style["color"],
                alpha=0.30,
                label=f"{style['label']} (valid n={valid_n:,}/{total_n:,})",
            )
            median = float(np.median(values))
            ax.axvline(
                median,
                color=style["color"],
                linestyle=":",
                linewidth=2.0,
                label=f"{style['label']} median",
            )

        if np.isfinite(oracle_spa):
            ax.axvline(
                oracle_spa,
                color="black",
                linestyle="--",
                linewidth=1.8,
                label="Full-support Oracle SPA",
            )

        ax.set_xlim(low, high)
        ax.set_xlabel("Estimated SPA revenue")
        ax.set_ylabel("Share of simulations")
        ax.grid(True, axis="y", alpha=0.2)
        fig.legend(*ax.get_legend_handles_labels(), fontsize=16, ncol=2,
                   loc="upper center", bbox_to_anchor=(.54, .99))

        out_path = output_dir / (
            f"counterfactual_distribution_spa_completions_{key.scenario_id}_"
            f"L{int(key.L)}_bw{float(key.bandwidth_scalar):g}.png"
        )
        fig.subplots_adjust(left=.12, right=.96, bottom=.13, top=.78)
        _append_design_footnote(fig, _counterfactual_design_note(
            run_configuration, str(key.scenario_id), float(key.bandwidth_scalar), normalized=False))
        fig.savefig(out_path, dpi=_STANDARD_DPI)
        plt.close(fig)
        paths.append(out_path)
    return paths


def plot_counterfactual_distributions(
    estimate_table: pd.DataFrame | Path | str,
    summary_table: pd.DataFrame | Path | str,
    output_dir: Path | str,
) -> list[Path]:
    """Plot granular seed-level distributions for every mechanism and completion mode."""
    estimates = _read_table(estimate_table)
    summary = _read_table(summary_table)
    if estimates.empty:
        return []
    missing = sorted(set(COUNTERFACTUAL_ESTIMATE_COLUMNS).difference(estimates.columns))
    if missing:
        raise ValueError(f"Counterfactual estimates are missing columns: {', '.join(missing)}")

    plt = _get_pyplot()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    keys = estimates[["scenario_id", "bandwidth_scalar"]].drop_duplicates()
    for key in keys.itertuples(index=False):
        setting = estimates[
            (estimates["scenario_id"] == key.scenario_id)
            & np.isclose(estimates["bandwidth_scalar"].to_numpy(dtype=float), float(key.bandwidth_scalar))
        ]
        for mechanism_tag, mechanism, mechanism_label in _COUNTERFACTUAL_DISTRIBUTION_MECHANISMS:
            mechanism_rows = setting[setting["mechanism"] == mechanism]
            for mode in _COUNTERFACTUAL_MASS_MODES:
                part = mechanism_rows[mechanism_rows["mass_completion"] == mode]
                l_values = sorted(part["L"].astype(int).unique())
                all_values = pd.to_numeric(part["estimated_revenue"], errors="coerce").to_numpy(dtype=float)
                all_values = all_values[np.isfinite(all_values)]
                if not l_values or not all_values.size:
                    continue
                low, high = _distribution_zoom(all_values)
                truth_values = pd.to_numeric(
                    summary.loc[
                        (summary["scenario_id"] == key.scenario_id)
                        & np.isclose(
                            summary["bandwidth_scalar"].to_numpy(dtype=float),
                            float(key.bandwidth_scalar),
                        )
                        & (summary["mechanism"] == mechanism),
                        "true_value",
                    ],
                    errors="coerce",
                ).to_numpy(dtype=float)
                truth_values = truth_values[np.isfinite(truth_values)]
                if truth_values.size:
                    padding = 0.03 * max(high - low, 1e-3)
                    low = min(low, float(np.min(truth_values)) - padding)
                    high = max(high, float(np.max(truth_values)) + padding)
                bins = np.linspace(low, high, 81)
                ncols = 3
                nrows = int(np.ceil(len(l_values) / ncols))
                fig, axes = plt.subplots(nrows, ncols, figsize=_STANDARD_FIGSIZE, sharex=True, sharey=True)
                axes = np.atleast_1d(axes).reshape(-1)
                style = _COUNTERFACTUAL_MODE_STYLE[mode]
                for ax, l_value in zip(axes, l_values):
                    rows_l = part[part["L"].astype(int) == l_value]
                    values = pd.to_numeric(rows_l["estimated_revenue"], errors="coerce").to_numpy(dtype=float)
                    values = values[np.isfinite(values)]
                    if values.size:
                        ax.hist(
                            values,
                            bins=bins,
                            weights=np.full(values.size, 1.0 / values.size),
                            histtype="stepfilled",
                            linewidth=1.3,
                            edgecolor=style["color"],
                            facecolor=style["color"],
                            alpha=0.28,
                            label=f"{mechanism_label} · {style['label']}",
                        )
                        median = float(np.median(values))
                        ax.axvline(median, color="black", linestyle=":", linewidth=1.2, label="median")
                        outside = float(100.0 * np.mean((values < low) | (values > high)))
                        ax.text(
                            0.98,
                            0.95,
                            f"n={values.size:,}; outside={outside:.1f}%",
                            transform=ax.transAxes,
                            ha="right",
                            va="top",
                            fontsize=12,
                        )
                    truth_rows = summary[
                        (summary["scenario_id"] == key.scenario_id)
                        & np.isclose(summary["bandwidth_scalar"].to_numpy(dtype=float), float(key.bandwidth_scalar))
                        & (summary["L"].astype(int) == l_value)
                        & (summary["mechanism"] == mechanism)
                    ]
                    if not truth_rows.empty:
                        truth = float(truth_rows.iloc[0]["true_value"])
                        if np.isfinite(truth):
                            ax.axvline(truth, color="firebrick", linestyle="--", linewidth=1.4, label="truth")
                    ax.set_title(f"L={l_value}")
                    ax.set_xlim(low, high)
                    ax.grid(True, axis="y", alpha=0.2)
                for ax in axes[len(l_values):]:
                    ax.set_visible(False)
                for ax in axes[-ncols:]:
                    if ax.get_visible():
                        ax.set_xlabel("Estimated revenue")
                for ax in axes[::ncols]:
                    ax.set_ylabel("Share of simulations")
                handles, labels = axes[0].get_legend_handles_labels()
                if handles:
                    fig.legend(
                        handles,
                        labels,
                        loc="upper center",
                        bbox_to_anchor=(0.5, 0.995),
                        ncol=3,
                        frameon=False,
                        fontsize=14,
                    )
                out_path = output_dir / (
                    f"counterfactual_distribution_{mechanism_tag}_{mode}_"
                    f"{key.scenario_id}_bw{float(key.bandwidth_scalar):g}.png"
                )
                _save_figure(fig, out_path, top=0.88)
                plt.close(fig)
                paths.append(out_path)
    return paths


_COMPARISON_COMPOSITIONS = (
    ("baseline", "Baseline", "rev_fpa_structural", "rev_spa_hat"),
    ("add_type1", "+ type 1", "rev_fpa_cf_add_t1_hat_normalize", "rev_spa_cf_add_t1_hat"),
    ("add_type2", "+ type 2", "rev_fpa_cf_add_t2_hat_normalize", "rev_spa_cf_add_t2_hat"),
)


def _paired_counterfactual_statistics(
    rows: pd.DataFrame, metrics: list[str],
) -> pd.DataFrame:
    """Summarize a common finite seed sample without changing the saved attempts."""
    selected = rows[rows["estimated_metric"].isin(metrics)].copy()
    if selected.duplicated(["seed", "estimated_metric"]).any():
        raise ValueError("Counterfactual estimates contain duplicate seed/metric records.")
    selected["estimated_revenue"] = pd.to_numeric(selected["estimated_revenue"], errors="coerce")
    if "estimate_status" in selected:
        failed = selected["estimate_status"].notna() & selected["estimate_status"].ne("ok")
        selected.loc[failed, "estimated_revenue"] = np.nan
    values = selected.pivot(index="seed", columns="estimated_metric", values="estimated_revenue")
    values = values.reindex(columns=metrics).replace([np.inf, -np.inf], np.nan)
    paired = values.dropna(how="any")
    records = []
    for metric in metrics:
        sample = paired[metric].to_numpy(dtype=float)
        records.append({
            "estimated_metric": metric,
            "paired_n": len(paired),
            "attempted_n": len(values),
            "marginal_valid_n": int(values[metric].notna().sum()),
            "estimated_mean": float(np.mean(sample)) if sample.size else np.nan,
            "estimated_p5": float(np.percentile(sample, 5)) if sample.size else np.nan,
            "estimated_p95": float(np.percentile(sample, 95)) if sample.size else np.nan,
        })
    return pd.DataFrame(records)


def _counterfactual_reference(summary: pd.DataFrame, metric: str, kind: str) -> float:
    """Only draw a reference whose scientific meaning is explicitly recorded."""
    if kind == "full_support_oracle" and "oracle_value" in summary:
        rows = summary[summary["estimated_metric"] == metric]
        values = pd.to_numeric(rows["oracle_value"], errors="coerce").to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if values.size:
            if not np.allclose(values, values[0], rtol=1e-10, atol=1e-10):
                raise ValueError(f"Conflicting {kind} references for {metric}.")
            return float(values[0])
    if "reference_kind" not in summary:
        return np.nan
    rows = summary[(summary["estimated_metric"] == metric) & (summary["reference_kind"] == kind)]
    values = pd.to_numeric(rows["true_value"], errors="coerce").to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    if not values.size:
        return np.nan
    if not np.allclose(values, values[0], rtol=1e-10, atol=1e-10):
        raise ValueError(f"Conflicting {kind} references for {metric}.")
    return float(values[0])


def plot_shared_counterfactual_comparisons(
    estimates: pd.DataFrame, summary: pd.DataFrame, output_dir: Path | str,
    run_configuration: dict | None = None,
) -> list[Path]:
    """Plot the common-normalization comparison and SPA completion/entry study."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plt = _get_pyplot()
    normalized_metrics = [metric for _, _, fpa, spa in _COMPARISON_COMPOSITIONS
                          for metric in (fpa, f"{spa}_normalize")]
    spa_metrics = [f"{spa}_{mode}" for _, _, _, spa in _COMPARISON_COMPOSITIONS
                   for mode in _COUNTERFACTUAL_MASS_MODES]
    keys = estimates[["scenario_id", "bandwidth_scalar"]].drop_duplicates().sort_values(
        ["scenario_id", "bandwidth_scalar"])
    paths: list[Path] = []
    plot_records: list[pd.DataFrame] = []
    format_styles = {"FPA": ("#0072b2", "o"), "SPA": ("#d55e00", "s")}
    for key in keys.itertuples(index=False):
        rows = estimates[(estimates["scenario_id"] == key.scenario_id)
                         & np.isclose(estimates["bandwidth_scalar"], key.bandwidth_scalar)]
        refs = summary[(summary["scenario_id"] == key.scenario_id)
                       & np.isclose(summary["bandwidth_scalar"], key.bandwidth_scalar)]
        l_values = sorted(rows["L"].astype(int).unique())
        if not l_values:
            continue
        stats = {}
        for family, metrics in (("normalized", normalized_metrics), ("spa_modes", spa_metrics)):
            for l_value in l_values:
                table = _paired_counterfactual_statistics(rows[rows["L"].astype(int) == l_value], metrics)
                table = table.assign(scenario_id=key.scenario_id, bandwidth_scalar=key.bandwidth_scalar,
                                     L=l_value, comparison_family=family)
                plot_records.append(table)
                stats[family, l_value] = table.set_index("estimated_metric")

        ncols = min(3, len(l_values))
        nrows = int(np.ceil(len(l_values) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=_STANDARD_FIGSIZE, squeeze=False, sharey=True)
        for ax, l_value in zip(axes.flat, l_values):
            table = stats["normalized", l_value]
            count = table.iloc[0]
            for index, (_, _, fpa, spa) in enumerate(_COMPARISON_COMPOSITIONS):
                for offset, (auction, metric) in zip((-.12, .12), (("FPA", fpa), ("SPA", f"{spa}_normalize"))):
                    color, marker = format_styles[auction]
                    record = table.loc[metric]
                    x = index + offset
                    if np.isfinite(record.estimated_mean):
                        ax.vlines(x, record.estimated_p5, record.estimated_p95, color=color, linewidth=1.4)
                        ax.plot(x, record.estimated_mean, marker=marker, color=color, linestyle="none",
                                label=f"{auction} normalized" if index == 0 else "_nolegend_")
                    population = _counterfactual_reference(refs[refs["L"].astype(int) == l_value], metric,
                                                           "population_normalized_fixed_B1")
                    if np.isfinite(population):
                        ax.plot(x, population, marker="_", markersize=11, markeredgewidth=1.7,
                                color=color, linestyle="none", label="Population normalization (fixed B1)"
                                if index == 0 and auction == "FPA" else "_nolegend_")
                    oracle = _counterfactual_reference(refs[refs["L"].astype(int) == l_value], metric,
                                                       "full_support_oracle")
                    if np.isfinite(oracle):
                        ax.plot(x, oracle, marker="D", fillstyle="none", markersize=5, color=color,
                                linestyle="none", label="Full-support oracle (reference)"
                                if index == 0 and auction == "FPA" else "_nolegend_")
            ax.set_title(f"L = {l_value:,}", fontsize=12)
            ax.set_xticks(range(3), [label for _, label, _, _ in _COMPARISON_COMPOSITIONS], fontsize=11)
            ax.tick_params(axis="y", labelsize=11)
            ax.set_xlim(-.5, 2.5)
            ax.grid(axis="y", alpha=.2)
            if int(count.paired_n) == 0:
                ax.text(.5, .5, "No jointly valid estimates", transform=ax.transAxes,
                        ha="center", va="center", fontsize=10)
        for ax in list(axes.flat)[len(l_values):]:
            ax.set_visible(False)
        handles, labels = [], []
        for ax in axes.flat:
            for handle, label in zip(*ax.get_legend_handles_labels()):
                if label not in labels:
                    handles.append(handle)
                    labels.append(label)
        legend_items = dict(zip(labels, handles))
        legend_order = [label for label in ("FPA normalized", "Population normalization (fixed B1)",
                                           "SPA normalized", "Full-support oracle (reference)")
                        if label in legend_items]
        fig.legend([legend_items[label] for label in legend_order], legend_order,
                   loc="upper center", ncol=2 if len(legend_order) == 4 else 3, fontsize=10)
        fig.supylabel("Expected revenue", x=.02, fontsize=15)
        paired_counts = [f"{value:,}: {int(stats['normalized', value].iloc[0].paired_n):,}/"
                         f"{int(stats['normalized', value].iloc[0].attempted_n):,}" for value in l_values]
        paired_lines = "\n".join(";  ".join(paired_counts[start:start + 3])
                                  for start in range(0, len(paired_counts), 3))
        fig.text(.5, .025, "Paired n / attempted by L: " + paired_lines +
                 "\nMeans and 5th–95th percentiles; paired across all six normalized revenues within each L.\n"
                 "Population normalization uses fixed B1; oracle markers use full support. Neither is a finite-sample expectation.",
                 ha="center", fontsize=8.5)
        fig.subplots_adjust(left=.09, right=.98, bottom=.20,
                            top=.82 if len(legend_order) == 4 else .86, wspace=.20, hspace=.47)
        path = output_dir / f"counterfactual_normalized_comparison_{key.scenario_id}_bw{key.bandwidth_scalar:g}.png"
        _append_design_footnote(fig, _counterfactual_design_note(
            run_configuration, str(key.scenario_id), float(key.bandwidth_scalar), normalized=True))
        fig.savefig(path, dpi=_STANDARD_DPI)
        plt.close(fig)
        paths.append(path)

        fig, axes = plt.subplots(1, 3, figsize=_STANDARD_FIGSIZE, sharey=True)
        for ax, (_, label, _, spa) in zip(axes, _COMPARISON_COMPOSITIONS):
            for mode in _COUNTERFACTUAL_MASS_MODES:
                style = _COUNTERFACTUAL_MODE_STYLE[mode]
                metric = f"{spa}_{mode}"
                series = pd.DataFrame([stats["spa_modes", value].loc[metric] for value in l_values])
                means = series["estimated_mean"].to_numpy(dtype=float)
                ax.plot(l_values, means, color=style["color"], marker=style["marker"],
                        linestyle=style["linestyle"], linewidth=1.8, markersize=4,
                        label="Normalized benchmark" if mode == "normalize" else mode.capitalize())
                ax.vlines(l_values, series["estimated_p5"], series["estimated_p95"],
                          color=style["color"], alpha=.35, linewidth=1)
                reference_kind = "population_normalized_fixed_B1" if mode == "normalize" else "population_spa_completion"
                reference = _counterfactual_reference(refs, metric, reference_kind)
                if np.isfinite(reference):
                    ax.axhline(reference, color=style["color"], linestyle=":", linewidth=1.2,
                               label="Population normalized (fixed B1)" if mode == "normalize"
                               else f"Population {mode} completion")
            oracle = _counterfactual_reference(refs, f"{spa}_normalize", "full_support_oracle")
            if np.isfinite(oracle):
                ax.axhline(oracle, color="gray", linestyle="--", linewidth=1.2,
                           label="Full-support oracle")
            ax.set_title(label, fontsize=15)
            ax.set_xscale("log")
            ax.set_xticks(l_values, [f"{value:,}" for value in l_values], rotation=45, ha="right", fontsize=10)
            ax.tick_params(axis="y", labelsize=11)
            ax.set_xlabel("Auctions L", fontsize=12)
            ax.grid(axis="y", alpha=.2)
            if all(int(stats["spa_modes", value].iloc[0].paired_n) == 0 for value in l_values):
                ax.text(.5, .5, "No jointly valid estimates", transform=ax.transAxes,
                        ha="center", va="center", fontsize=10)
        handles, labels = axes[0].get_legend_handles_labels()
        legend_items = dict(zip(labels, handles))
        # Matplotlib fills columns first; group each estimate with its reference.
        legend_order = [label for label in ("Normalized benchmark", "Population normalized (fixed B1)",
                        "Full-support oracle", "Pessimistic", "Population pessimistic completion",
                        "Optimistic", "Population optimistic completion")
                        if label in legend_items]
        fig.legend([legend_items[label] for label in legend_order], legend_order,
                   loc="upper center", ncol=3, fontsize=10)
        fig.supylabel("Expected SPA revenue", x=.02, fontsize=15)
        counts = [f"{value:,}: {int(stats['spa_modes', value].iloc[0].paired_n):,}/"
                  f"{int(stats['spa_modes', value].iloc[0].attempted_n):,}" for value in l_values]
        count_lines = "\n".join(";  ".join(counts[start:start + 3]) for start in range(0, len(counts), 3))
        fig.text(.5, .025, "Paired n / attempted by L: " + count_lines +
                 "\nMeans and 5th–95th percentiles; common seeds across all nine SPA revenues within each L.\n"
                 "Normalization changes interior probabilities and need not lie between the completion endpoints.",
                 ha="center", fontsize=8.5)
        fig.subplots_adjust(left=.09, right=.98, bottom=.25, top=.80, wspace=.15)
        path = output_dir / f"counterfactual_spa_compositions_{key.scenario_id}_bw{key.bandwidth_scalar:g}.png"
        _append_design_footnote(fig, _counterfactual_design_note(
            run_configuration, str(key.scenario_id), float(key.bandwidth_scalar), normalized=True))
        fig.savefig(path, dpi=_STANDARD_DPI)
        plt.close(fig)
        paths.append(path)
    if plot_records:
        pd.concat(plot_records, ignore_index=True).to_csv(
            output_dir / "counterfactual_comparison_plot_summary.csv", index=False)
    return paths


def plot_counterfactual_diagnostics(
    summary_table: pd.DataFrame | Path | str,
    output_dir: Path | str = Path("outputs/analysis/counterfactuals"),
    estimate_table: pd.DataFrame | Path | str | None = None,
    *,
    run_configuration: dict | None = None,
) -> tuple[Path | None, list[Path]]:
    summary_df = _read_table(summary_table)
    output_dir = Path(output_dir)
    if summary_df.empty:
        return None, []
    if "mechanism" not in summary_df.columns:
        return None, []
    _validate_counterfactual_summary(summary_df)
    output_dir.mkdir(parents=True, exist_ok=True)
    configuration_path = output_dir / "counterfactual_plot_configuration.json"
    if run_configuration is not None:
        configuration_path.write_text(json.dumps(run_configuration, indent=2, sort_keys=True) + "\n")
    elif configuration_path.is_file():
        run_configuration = json.loads(configuration_path.read_text())

    summary_csv = output_dir / "counterfactual_summary.csv"
    summary_df.reindex(columns=[*COUNTERFACTUAL_REVENUE_COLUMNS,
                               *(col for col in summary_df if col not in COUNTERFACTUAL_REVENUE_COLUMNS)]).to_csv(
        summary_csv, index=False)

    plot_paths: list[Path] = []
    estimates_df = _read_table(estimate_table) if estimate_table is not None else None
    new_design = summary_df["estimated_metric"].astype(str).str.startswith("rev_spa_cf_add_t")
    new_keys = set(summary_df.loc[new_design, ["scenario_id", "bandwidth_scalar"]].itertuples(index=False, name=None))
    shared_mask = pd.Series([(row.scenario_id, row.bandwidth_scalar) in new_keys
                             for row in summary_df.itertuples()], index=summary_df.index)
    legacy_summary = summary_df.loc[~shared_mask]
    if new_keys:
        if estimates_df is None:
            raise ValueError("Shared counterfactual comparisons require seed-level estimates for paired summaries.")
        estimate_mask = [(row.scenario_id, row.bandwidth_scalar) in new_keys for row in estimates_df.itertuples()]
        plot_paths.extend(plot_shared_counterfactual_comparisons(
            estimates_df.loc[estimate_mask], summary_df.loc[shared_mask], output_dir, run_configuration))
    y_limits = PLOT_AXIS_CONTRACT["counterfactual_revenue_y"]
    plot_paths.extend(
        _plot_counterfactual_spa_by_sample_size(legacy_summary, output_dir, y_limits=y_limits)
    )
    plot_paths.extend(
        _plot_counterfactual_grouped_bars(
            legacy_summary,
            output_dir,
            mechanism="t1",
            y_limits=y_limits,
        )
    )
    plot_paths.extend(
        _plot_counterfactual_grouped_bars(
            legacy_summary,
            output_dir,
            mechanism="t2",
            y_limits=y_limits,
        )
    )
    plot_paths.extend(
        _plot_counterfactual_all_mechanisms(legacy_summary, output_dir, y_limits=y_limits)
    )
    if estimates_df is not None:
        estimates_csv = output_dir / "counterfactual_estimates.csv"
        estimates_df.reindex(columns=[*COUNTERFACTUAL_ESTIMATE_COLUMNS,
                                     *(col for col in estimates_df if col not in COUNTERFACTUAL_ESTIMATE_COLUMNS)]).to_csv(
            estimates_csv, index=False)
        legacy_estimates = estimates_df.loc[
            [(row.scenario_id, row.bandwidth_scalar) not in new_keys for row in estimates_df.itertuples()]]
        plot_paths.extend(
            plot_counterfactual_distributions(legacy_estimates, legacy_summary, output_dir)
        )
        plot_paths.extend(
            _plot_spa_completion_distribution_overlays(estimates_df, summary_df, output_dir, run_configuration)
        )
    return summary_csv, plot_paths


def plot_densities(
    density_table: pd.DataFrame | Path | str,
    output_dir: Path | str = Path("outputs/analysis/density_plots"),
    *,
    x_min: float = PLOT_AXIS_CONTRACT["density_x"][0],
    x_max: float = PLOT_AXIS_CONTRACT["density_x"][1],
    include_mean_density: bool = True,
    y_min: float = 0.0,
    y_max: float | None = None,
) -> list[Path]:
    density_df = _read_table(density_table)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    contract_y = PLOT_AXIS_CONTRACT["density_y"]
    y_limits = (float(y_min), contract_y[1] if y_max is None else float(y_max))

    plot_paths: list[Path] = []
    for scenario_id, type_label, bw in _scenario_type_bandwidth_keys(density_df):
        plot_paths.extend(
            _plot_density_for_setting(
                density_df=density_df,
                scenario_id=scenario_id,
                type_label=type_label,
                bandwidth_scalar=bw,
                output_dir=output_dir,
                x_min=float(x_min),
                x_max=float(x_max),
                include_mean_density=bool(include_mean_density),
                y_limits=y_limits,
            )
        )
    return plot_paths

def plot_pointwise_metrics_by_sample_size(
    pointwise_table: pd.DataFrame | Path | str,
    output_dir: Path | str = Path("outputs/analysis/MSE_pseudoval_plots"),
    *,
    x_min: float = PLOT_AXIS_CONTRACT["pointwise_x"][0],
    x_max: float = PLOT_AXIS_CONTRACT["pointwise_x"][1],
    mse_y_max: float | None = None,
    variance_y_max: float | None = None,
) -> list[Path]:
    pointwise_df = _read_table(pointwise_table)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    y_limits = _metric_plot_limits(
        mse_y_max=mse_y_max,
        variance_y_max=variance_y_max,
    )

    plot_paths: list[Path] = []
    for scenario_id, type_label, bw in _scenario_type_bandwidth_keys(pointwise_df):
        plot_paths.extend(
            _plot_pointwise_metrics_for_setting(
                pointwise_df=pointwise_df,
                scenario_id=scenario_id,
                type_label=type_label,
                bandwidth_scalar=bw,
                output_dir=output_dir,
                x_min=float(x_min),
                x_max=float(x_max),
                y_limits=y_limits,
            )
        )
    return plot_paths


def build_analysis_plots(analysis_root: Path | str, *, run_configuration: dict | None = None) -> dict[str, list[Path]]:
    """Build figures from saved tables and design metadata, without refitting."""
    root = Path(analysis_root)
    csv_dir = root / "simulation_csvs"
    csv_paths = {
        "summary": csv_dir / "summary_metrics.csv",
        "pointwise": csv_dir / "pointwise_metrics.csv",
        "density": csv_dir / "density_metrics.csv",
    }
    missing = [path for path in csv_paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing analysis table(s): {', '.join(map(str, missing))}")

    summary = pd.read_csv(csv_paths["summary"])
    pointwise = pd.read_csv(csv_paths["pointwise"])
    density = pd.read_csv(csv_paths["density"])
    paths = {
        "density": plot_densities(
            density_table=density,
            output_dir=root / "density_plots",
            include_mean_density=True,
        ),
        "pointwise_by_sample_size": plot_pointwise_metrics_by_sample_size(
            pointwise_table=pointwise,
            output_dir=root / "MSE_pseudoval_plots",
        ),
        "pointwise_by_bandwidth": plot_pointwise_metrics_by_bandwidth(
            pointwise_table=pointwise,
            output_dir=root / "MSE_pseudoval_plots",
            l_values=sorted(int(value) for value in pointwise["L"].dropna().unique()),
        ),
        "weighted_by_bandwidth": plot_weighted_metrics_by_bandwidth(
            summary_table=summary,
            output_dir=root / "MSE_bandwidth_plots",
        ),
    }

    counterfactual_dir = root / "counterfactuals"
    counterfactual_summary = counterfactual_dir / "counterfactual_summary.csv"
    counterfactual_estimates = counterfactual_dir / "counterfactual_estimates.csv"
    if counterfactual_summary.is_file() and counterfactual_estimates.is_file():
        _, paths["counterfactual"] = plot_counterfactual_diagnostics(
            summary_table=counterfactual_summary,
            output_dir=counterfactual_dir,
            estimate_table=counterfactual_estimates,
            run_configuration=run_configuration,
        )
    else:
        paths["counterfactual"] = []
    return paths
