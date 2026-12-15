from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from heterogeneous_auctions.simulation import diagnostics
from heterogeneous_auctions.simulation.scenario_metrics import (
    COUNTERFACTUAL_ESTIMATE_COLUMNS,
    COUNTERFACTUAL_REVENUE_COLUMNS,
)


def _spa_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    common = {
        "scenario_id": "hetero_winner",
        "setting": "hetero_winner",
        "is_heterogeneous": True,
        "winner_only": True,
        "n1": 3,
        "n2": 2,
        "total_bidders": 5,
        "L": 2500,
        "bandwidth_scalar": 1.0,
    }
    values = {
        "pessimistic": [1.38, 1.40, np.nan, 1.42],
        "optimistic": [1.44, 1.46, 1.48, 1.50],
    }
    estimate_rows = []
    for mode, mode_values in values.items():
        for seed, value in enumerate(mode_values, start=1):
            estimate_rows.append(
                {
                    **common,
                    "seed": seed,
                    "mechanism": "switch_to_spa",
                    "mass_completion": mode,
                    "estimated_metric": f"rev_spa_hat_{mode}",
                    "estimated_revenue": value,
                    "counterfactual_error": "" if np.isfinite(value) else "invalid fit",
                }
            )
    estimates = pd.DataFrame(estimate_rows).reindex(columns=COUNTERFACTUAL_ESTIMATE_COLUMNS)

    summary_rows = []
    for mode, mode_values in values.items():
        finite = np.asarray(mode_values, dtype=float)
        finite = finite[np.isfinite(finite)]
        summary_rows.append(
            {
                **common,
                "n_sims": 4,
                "seed_start": 1,
                "seed_end": 4,
                "mechanism": "switch_to_spa",
                "mass_completion": mode,
                "estimated_metric": f"rev_spa_hat_{mode}",
                "estimated_mean": float(np.mean(finite)),
                "estimated_variance": float(np.var(finite)),
                "estimated_n": int(finite.size),
                "estimated_p5": float(np.percentile(finite, 5)),
                "estimated_p95": float(np.percentile(finite, 95)),
                "true_metric": "rev_spa_true",
                "true_value": 1.43,
                "theoretical_revenue_error": "",
            }
        )
    summary = pd.DataFrame(summary_rows).reindex(columns=COUNTERFACTUAL_REVENUE_COLUMNS)
    return estimates, summary


def test_spa_completion_overlay_has_common_bins_and_requested_styles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    estimates, summary = _spa_tables()
    hist_calls: list[dict] = []
    captured: dict = {}
    original_hist = Axes.hist

    def _capture_hist(self, x, *args, **kwargs):
        hist_calls.append(
            {
                "bins": np.asarray(kwargs["bins"], dtype=float),
                "color": kwargs["facecolor"],
                "alpha": kwargs["alpha"],
                "label": kwargs["label"],
            }
        )
        return original_hist(self, x, *args, **kwargs)

    def _capture_savefig(self, *args, **kwargs):
        ax = self.axes[0]
        captured["legend"] = ax.get_legend_handles_labels()[1]
        captured["lines"] = [
            (float(line.get_xdata()[0]), line.get_color(), line.get_linestyle())
            for line in ax.lines
        ]
        captured["texts"] = [text.get_text() for text in ax.texts]

    monkeypatch.setattr(Axes, "hist", _capture_hist)
    monkeypatch.setattr(Figure, "savefig", _capture_savefig)

    paths = diagnostics._plot_spa_completion_distribution_overlays(estimates, summary, tmp_path)

    assert [path.name for path in paths] == [
        "counterfactual_distribution_spa_completions_hetero_winner_L2500_bw1.png"
    ]
    assert len(hist_calls) == 2
    assert len(hist_calls[0]["bins"]) == 41
    assert np.array_equal(hist_calls[0]["bins"], hist_calls[1]["bins"])
    assert {call["color"] for call in hist_calls} == {"#d62728", "#1f77b4"}
    assert all(call["alpha"] == pytest.approx(0.30) for call in hist_calls)
    assert "Pessimistic (valid n=3/4)" in captured["legend"]
    assert "Optimistic (valid n=4/4)" in captured["legend"]
    assert (1.40, "#d62728", ":") in captured["lines"]
    assert (1.47, "#1f77b4", ":") in captured["lines"]
    assert (1.43, "black", "--") in captured["lines"]
    assert "Full-support Oracle SPA" in captured["legend"]
    assert captured["texts"] == []


def test_counterfactual_orchestration_adds_spa_completion_overlay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    estimates, summary = _spa_tables()
    monkeypatch.setattr(diagnostics, "_plot_counterfactual_spa_by_sample_size", lambda *args, **kwargs: [])
    monkeypatch.setattr(diagnostics, "_plot_counterfactual_grouped_bars", lambda *args, **kwargs: [])
    monkeypatch.setattr(diagnostics, "_plot_counterfactual_all_mechanisms", lambda *args, **kwargs: [])
    monkeypatch.setattr(diagnostics, "plot_counterfactual_distributions", lambda *args, **kwargs: [])

    _, paths = diagnostics.plot_counterfactual_diagnostics(
        summary,
        output_dir=tmp_path,
        estimate_table=estimates,
    )

    expected = tmp_path / "counterfactual_distribution_spa_completions_hetero_winner_L2500_bw1.png"
    assert expected in paths
    assert expected.exists()
