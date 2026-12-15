"""CSV-driven plotting helpers for simulation outputs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from heterogeneous_auctions.paths import STYLE_MPLSTYLE_PATH
from heterogeneous_auctions.plot_contract import PLOT_AXIS_CONTRACT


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
    ]

    out_paths: list[Path] = []
    l_values = sorted(int(v) for v in subset["L"].dropna().unique().tolist())
    slug = scenario_id if type_label == "overall" else f"{scenario_id}_{type_label}"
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


def plot_pointwise_metrics_by_bandwidth(
    pointwise_table: pd.DataFrame | Path | str,
    output_dir: Path | str = Path("simulation/.cache/analysis/MSE_pseudoval_plots"),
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

    metrics = ("mse",)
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


_COUNTERFACTUAL_DISTRIBUTION_MECHANISMS = (
    ("spa", "switch_to_spa", "SPA"),
    ("add_t1", "add_one_type1", "Add Type 1"),
    ("add_t2", "add_one_type2", "Add Type 2"),
)


def plot_densities(
    density_table: pd.DataFrame | Path | str,
    output_dir: Path | str = Path("simulation/.cache/analysis/density_plots"),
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
    output_dir: Path | str = Path("simulation/.cache/analysis/MSE_pseudoval_plots"),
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


def build_analysis_plots(analysis_root: Path | str) -> dict[str, list[Path]]:
    """Plot all estimated densities and the two MSE comparisons used in the paper."""
    root = Path(analysis_root)
    density = pd.read_csv(root / "simulation_csvs/density_metrics.csv")
    pointwise = pd.read_csv(root / "simulation_csvs/pointwise_metrics.csv")
    winner = pointwise.loc[pointwise.scenario_id.eq("hetero_winner") & pointwise.type_label.eq("type_1")]
    return {
        "density": plot_densities(density, root / "density_plots"),
        "mse_by_sample_size": plot_pointwise_metrics_by_sample_size(
            winner.loc[winner.bandwidth_scalar.eq(1.)], root / "MSE_pseudoval_plots"),
        "mse_by_bandwidth": plot_pointwise_metrics_by_bandwidth(
            winner.loc[winner.L.eq(2500)], root / "MSE_pseudoval_plots", l_values=[2500]),
    }
