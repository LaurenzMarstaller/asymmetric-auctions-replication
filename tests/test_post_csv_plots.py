from pathlib import Path

import pandas as pd

from heterogeneous_auctions.plot_contract import PLOT_AXIS_CONTRACT, PLOT_AXIS_CONTRACT_VERSION
from heterogeneous_auctions.simulation.diagnostics import (
    _get_pyplot,
    plot_pointwise_metrics_by_bandwidth,
    plot_pointwise_metrics_by_sample_size,
    plot_densities,
    plot_weighted_metrics_by_bandwidth,
)


def _toy_density_df() -> pd.DataFrame:
    rows = []
    trim_bounds = {
        "median_trim_pseudo_low_raw": 0.25,
        "median_trim_pseudo_high_raw": 0.75,
        "median_trim_pseudo_low_padded": 0.30,
        "median_trim_pseudo_high_padded": 0.70,
    }
    for bw in (1.0, 2.0):
        for l_val in (100, 200):
            for x, median in ((0.2, 0.4), (0.8, 0.6)):
                rows.append(
                    {
                        "scenario_id": "homo_all",
                        "type_label": "overall",
                        "L": l_val,
                        "bandwidth_scalar": bw,
                        "pseudo_value": x,
                        "density_p5": median - 0.05,
                        "density_median": median,
                        "density_mean": median + 0.02,
                        "density_p95": median + 0.05,
                        "true_density": median + 0.01,
                        **trim_bounds,
                    }
                )
    return pd.DataFrame(rows)


def _toy_pointwise_df() -> pd.DataFrame:
    rows = []
    trim_bounds = {
        "median_trim_pseudo_low_raw": 0.25,
        "median_trim_pseudo_high_raw": 0.75,
        "median_trim_pseudo_low_padded": 0.30,
        "median_trim_pseudo_high_padded": 0.70,
    }
    for bw in (1.0, 2.0):
        for l_val in (100, 200):
            for x, mse, bias, var in ((0.2, 0.12, -0.05, 0.09), (0.8, 0.08, 0.03, 0.06)):
                rows.append(
                    {
                        "scenario_id": "homo_all",
                        "type_label": "overall",
                        "L": l_val,
                        "bandwidth_scalar": bw,
                        "pseudo_value": x,
                        "mse": mse,
                        "bias": bias,
                        "variance": var,
                        **trim_bounds,
                    }
                )
    return pd.DataFrame(rows)


def _toy_summary_df() -> pd.DataFrame:
    rows = []
    for bw in (1.0, 2.0):
        for l_val in (100, 200):
            rows.append(
                {
                    "scenario_id": "homo_all",
                    "type_label": "overall",
                    "L": l_val,
                    "bandwidth_scalar": bw,
                    "weighted_mean_mse": 0.1 / bw + l_val * 1e-5,
                    "weighted_mean_bias": -0.01 / bw + l_val * 1e-6,
                    "weighted_mean_variance": 0.08 / bw + l_val * 5e-6,
                }
            )
    return pd.DataFrame(rows)


def test_plot_axis_contract_is_complete_and_ordered() -> None:
    assert PLOT_AXIS_CONTRACT_VERSION == "2026-08-v2"
    assert PLOT_AXIS_CONTRACT["density_y"] == (0.0, 2.0)
    assert set(PLOT_AXIS_CONTRACT) == {
        "density_x",
        "density_y",
        "pointwise_x",
        "pointwise_mse_y",
        "pointwise_bias_y",
        "pointwise_variance_y",
        "bandwidth_x",
        "weighted_mse_y",
        "weighted_bias_y",
        "weighted_variance_y",
        "counterfactual_sample_size_x",
        "counterfactual_revenue_y",
    }
    assert all(low < high for low, high in PLOT_AXIS_CONTRACT.values())


def test_plot_functions_write_all_expected_families(tmp_path: Path) -> None:
    density_df = _toy_density_df()
    pointwise_df = _toy_pointwise_df()
    summary_df = _toy_summary_df()

    density_paths = plot_densities(
        density_table=density_df,
        output_dir=tmp_path / "density",
        x_min=0.0,
        x_max=1.0,
        include_mean_density=True,
    )
    assert len(density_paths) == 4

    by_sample_paths = plot_pointwise_metrics_by_sample_size(
        pointwise_table=pointwise_df,
        output_dir=tmp_path / "by_sample",
        x_min=0.0,
        x_max=1.0,
    )
    assert len(by_sample_paths) == 18

    by_bw_paths = plot_pointwise_metrics_by_bandwidth(
        pointwise_table=pointwise_df,
        output_dir=tmp_path / "by_bw",
        l_values=[100],
        x_min=0.0,
        x_max=1.0,
        mse_y_max=1.0,
        variance_y_max=1.0,
    )
    assert len(by_bw_paths) == 3

    weighted_paths = plot_weighted_metrics_by_bandwidth(
        summary_table=summary_df,
        output_dir=tmp_path / "weighted",
    )
    assert len(weighted_paths) == 3
    for path in density_paths + by_sample_paths + by_bw_paths + weighted_paths:
        assert path.exists()


def test_plots_use_repo_style_and_hide_trim_lines_from_legends(tmp_path: Path, monkeypatch) -> None:
    density_df = _toy_density_df()
    pointwise_df = _toy_pointwise_df()

    plt = _get_pyplot()
    assert plt.rcParams["legend.frameon"] is False
    assert plt.rcParams["savefig.dpi"] == 180.0
    assert plt.rcParams["savefig.bbox"] is None
    assert plt.rcParams["savefig.pad_inches"] == 0.0
    assert plt.rcParams["axes.grid"] is False
    assert plt.rcParams["font.family"] == ["serif"]
    assert plt.rcParams["axes.grid.axis"] == "x"

    import matplotlib.figure

    captured_titles: list[str] = []
    captured_legend_labels: list[str] = []
    captured_sizes: list[tuple[float, float]] = []
    captured_vertical_positions: set[float] = set()
    captured_axis_labels: set[tuple[str, str]] = set()
    original_savefig = matplotlib.figure.Figure.savefig

    def _capture_savefig(self, *args, **kwargs):
        width, height = self.get_size_inches()
        captured_sizes.append((round(float(width), 3), round(float(height), 3)))
        for ax in self.axes:
            captured_axis_labels.add((ax.get_xlabel(), ax.get_ylabel()))
            for line in ax.lines:
                xdata = line.get_xdata()
                if len(xdata) >= 2 and all(abs(float(x) - float(xdata[0])) < 1e-12 for x in xdata):
                    assert ax.get_ylabel() != "Density MSE"
                    captured_vertical_positions.add(round(float(xdata[0]), 2))
            captured_titles.append(ax.get_title())
            legend = ax.get_legend()
            if legend is not None:
                captured_legend_labels.extend(text.get_text() for text in legend.get_texts())
        return original_savefig(self, *args, **kwargs)

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", _capture_savefig)

    density_paths = plot_densities(
        density_table=density_df,
        output_dir=tmp_path / "density",
        x_min=0.0,
        x_max=1.0,
        include_mean_density=True,
    )
    pointwise_paths = plot_pointwise_metrics_by_bandwidth(
        pointwise_table=pointwise_df,
        output_dir=tmp_path / "by_bw",
        l_values=[100],
        x_min=0.0,
        x_max=1.0,
        mse_y_max=1.0,
        variance_y_max=1.0,
    )

    assert captured_titles
    assert all(title == "" for title in captured_titles)
    assert captured_legend_labels
    assert all("trim" not in label.lower() for label in captured_legend_labels)
    assert captured_sizes
    assert all(size == (10.0, 6.0) for size in captured_sizes)
    assert {0.30, 0.70}.issubset(captured_vertical_positions)
    assert ("(Pseudo) Valuation", "Density") in captured_axis_labels
    assert ("(Pseudo) Valuation", "Density MSE") in captured_axis_labels
    assert all(x_label == "(Pseudo) Valuation" for x_label, _ in captured_axis_labels)

    import matplotlib.image as mpimg

    pixel_sizes = {tuple(mpimg.imread(path).shape[:2]) for path in density_paths + pointwise_paths}
    assert pixel_sizes == {(1080, 1800)}


def test_fixed_axis_contract_keeps_separate_collections_comparable(tmp_path: Path, monkeypatch) -> None:
    first = _toy_density_df()
    second = first.copy()
    second["scenario_id"] = "symmetric_types_all"
    for column in ("density_p5", "density_median", "density_mean", "density_p95", "true_density"):
        second[column] = second[column] * 2.0

    import matplotlib.figure

    captured: list[tuple[tuple[float, float], tuple[float, float]]] = []

    def _capture_limits(self, *args, **kwargs):
        ax = self.axes[0]
        captured.append((tuple(ax.get_xlim()), tuple(ax.get_ylim())))

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", _capture_limits)

    plot_densities(
        first,
        tmp_path / "first",
        x_min=0.0,
        x_max=1.0,
    )
    plot_densities(
        second,
        tmp_path / "second",
        x_min=0.0,
        x_max=1.0,
    )

    assert PLOT_AXIS_CONTRACT_VERSION == "2026-08-v2"
    assert captured
    assert {x_limits for x_limits, _ in captured} == {(0.0, 1.0)}
    assert {y_limits for _, y_limits in captured} == {PLOT_AXIS_CONTRACT["density_y"]}
