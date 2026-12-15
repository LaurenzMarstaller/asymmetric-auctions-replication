import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

from heterogeneous_auctions.simulation import diagnostics


def _comparison_tables(l_values=(500, 1250)):
    estimates, summaries = [], []
    for L in l_values:
        context = {"scenario_id": "hetero_winner_spa", "L": L, "bandwidth_scalar": 1.0}
        for index, (composition, _, fpa, spa) in enumerate(diagnostics._COMPARISON_COMPOSITIONS):
            metrics = [(fpa, "normalize", "baseline_fpa_structural" if index == 0 else f"add_one_type{index}")]
            metrics += [(f"{spa}_{mode}", mode, "switch_to_spa" if index == 0 else f"spa_add_one_type{index}")
                        for mode in diagnostics._COUNTERFACTUAL_MASS_MODES]
            for metric, mode, mechanism in metrics:
                values = []
                for seed in range(1, 5):
                    value = 1 + index * .08 + seed * .01
                    if mode == "pessimistic":
                        value -= .1
                    elif mode == "optimistic":
                        value += .1
                    failed = ((metric == "rev_fpa_cf_add_t1_hat_normalize" and seed == 2)
                              or (metric == "rev_spa_hat_optimistic" and seed == 3))
                    values.append(np.nan if failed else value)
                    estimates.append({**context, "seed": seed, "mechanism": mechanism,
                                      "composition": composition, "mass_completion": mode,
                                      "estimated_metric": metric, "estimated_revenue": values[-1],
                                      "estimate_status": "failed" if failed else "ok",
                                      "target_error": "synthetic failure" if failed else "",
                                      "counterfactual_error": "", "extra_provenance": "retained"})
                summaries.append({**context, "mechanism": mechanism, "mass_completion": mode,
                                  "estimated_metric": metric, "estimated_mean": np.nanmean(values),
                                  "estimated_p5": np.nanpercentile(values, 5),
                                  "estimated_p95": np.nanpercentile(values, 95),
                                  "true_value": 1.1 + index * .08 + (.2 if mode == "optimistic" else 0),
                                  "reference_kind": "full_support_oracle" if mode == "normalize"
                                  else "population_spa_completion"})
    return pd.DataFrame(estimates), pd.DataFrame(summaries)


def test_pairing_excludes_otherwise_valid_unmatched_seeds_and_keeps_attempt_counts():
    estimates, _ = _comparison_tables((500,))
    metrics = ["rev_fpa_cf_add_t1_hat_normalize", "rev_spa_cf_add_t1_hat_normalize"]
    paired = diagnostics._paired_counterfactual_statistics(estimates, metrics).set_index("estimated_metric")
    assert list(paired["paired_n"]) == [3, 3]
    assert list(paired["attempted_n"]) == [4, 4]
    assert list(paired["marginal_valid_n"]) == [3, 4]
    assert paired.loc[metrics[1], "estimated_mean"] == pytest.approx(np.mean([1.09, 1.11, 1.12]))
    invalid = estimates.copy()
    invalid.loc[invalid["estimated_metric"] == metrics[0], "estimate_status"] = "failed"
    empty = diagnostics._paired_counterfactual_statistics(invalid, metrics)
    assert empty["paired_n"].eq(0).all()
    assert empty["estimated_mean"].isna().all()
    with pytest.raises(ValueError, match="duplicate"):
        diagnostics._paired_counterfactual_statistics(pd.concat([estimates, estimates]), metrics)


def test_references_are_selected_by_kind_without_guessing():
    _, summary = _comparison_tables((500,))
    assert np.isnan(diagnostics._counterfactual_reference(summary, "rev_spa_hat_pessimistic", "full_support_oracle"))
    assert diagnostics._counterfactual_reference(summary, "rev_spa_hat_pessimistic", "population_spa_completion") == 1.1
    assert np.isnan(diagnostics._counterfactual_reference(summary.drop(columns="reference_kind"), "rev_spa_hat_normalize", "full_support_oracle"))
    summary.loc[summary["mass_completion"] == "normalize", "reference_kind"] = "population_normalized_fixed_B1"
    summary["oracle_value"] = 1.43
    assert diagnostics._counterfactual_reference(summary, "rev_spa_hat_normalize", "population_normalized_fixed_B1") == 1.1
    assert diagnostics._counterfactual_reference(summary, "rev_spa_hat_normalize", "full_support_oracle") == 1.43


def test_new_plots_pair_seeds_preserve_raw_failures_and_skip_legacy_comparison(tmp_path, monkeypatch):
    estimates, summary = _comparison_tables()
    summary["oracle_value"] = 1.43
    summary.loc[summary["mass_completion"] == "normalize", "reference_kind"] = "population_normalized_fixed_B1"
    original = estimates.copy(deep=True)
    captured = []
    from matplotlib.figure import Figure
    original_save = Figure.savefig

    def capture(fig, path, **kwargs):
        captured.append((Path(path).name, [text.get_text() for text in fig.texts],
                         [text.get_text() for legend in fig.legends for text in legend.get_texts()]))
        return original_save(fig, path, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    monkeypatch.setattr(diagnostics, "_plot_spa_completion_distribution_overlays", lambda *args: [])
    configuration = {
        "fixed_bid_intervals": {"hetero_winner_spa": [.6, 1.7]},
        "spa_design_value_bounds": [.7, 2.3], "kernel": "triweight",
        "bid_interval_selection": "Selected on separate pilot seeds before production.",
        "value_grid": [0, 2.6], "grid_size": 1000,
        "counterfactual_config": {"interior_inference_region": [.9, 2.1],
                                  "normalization_smoothing_passes": 1,
                                  "normalization_quantile_trim": .001},
    }
    _, paths = diagnostics.plot_counterfactual_diagnostics(
        summary, tmp_path, estimates, run_configuration=configuration)
    assert {path.name for path in paths} == {
        "counterfactual_normalized_comparison_hetero_winner_spa_bw1.png",
        "counterfactual_spa_compositions_hetero_winner_spa_bw1.png",
    }
    assert all(path.exists() for path in paths)
    pd.testing.assert_frame_equal(estimates, original)
    saved = pd.read_csv(tmp_path / "counterfactual_estimates.csv")
    assert len(saved) == len(original)
    assert saved["target_error"].eq("synthetic failure").sum() == 4
    assert saved["extra_provenance"].eq("retained").all()
    plotted = pd.read_csv(tmp_path / "counterfactual_comparison_plot_summary.csv")
    assert plotted["paired_n"].eq(3).all()
    assert plotted["attempted_n"].eq(4).all()
    assert "Population pessimistic completion" in captured[1][2]
    assert "Population normalized (fixed B1)" in captured[1][2]
    assert "Population normalization (fixed B1)" in captured[0][2]
    assert "Full-support oracle" in captured[1][2]
    assert any("Neither is a finite-sample expectation" in text for text in captured[0][1])
    note = captured[0][1][-1]
    assert "B1 = [0.600000, 1.700000]" in note
    assert "separate pilot seeds" in note
    assert "five-point span 0.01041" in note
    assert "h = c × 1.06" in note
    assert "selected per draw" in note
    assert json.loads((tmp_path / "counterfactual_plot_configuration.json").read_text()) == configuration
    captured.clear()
    diagnostics.plot_counterfactual_diagnostics(summary, tmp_path, estimates)
    assert captured[0][1][-1] == note  # CSV-only replot retains the saved design note.


def test_comparison_plot_includes_all_sample_sizes_and_zero_valid_panel(tmp_path):
    estimates, summary = _comparison_tables((500, 1250, 2500, 5000, 12500, 25000))
    estimates.loc[(estimates["L"] == 1250) & (estimates["estimated_metric"] == "rev_spa_hat_normalize"), "estimated_revenue"] = np.nan
    paths = diagnostics.plot_shared_counterfactual_comparisons(estimates, summary, tmp_path)
    assert len(paths) == 2
    table = pd.read_csv(tmp_path / "counterfactual_comparison_plot_summary.csv")
    assert set(table["L"]) == {500, 1250, 2500, 5000, 12500, 25000}
    assert table.loc[table["L"] == 1250, "paired_n"].eq(0).all()


def test_completion_histogram_uses_separate_full_support_oracle(tmp_path, monkeypatch):
    from matplotlib.figure import Figure

    estimates, summary = _comparison_tables((500,))
    summary["oracle_value"] = 1.43
    captured = []

    def capture(fig, *args, **kwargs):
        captured.extend((line.get_label(), float(line.get_xdata()[0])) for line in fig.axes[0].lines)

    monkeypatch.setattr(Figure, "savefig", capture)
    diagnostics._plot_spa_completion_distribution_overlays(estimates, summary, tmp_path)
    assert ("Full-support Oracle SPA", 1.43) in captured
    assert ("Full-support Oracle SPA", 1.1) not in captured


def test_viewer_discovers_new_comparisons_and_preserves_legacy_requests():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is unavailable")
    source = (Path(__file__).resolve().parents[1] / "src/heterogeneous_auctions/viewer/index.html").read_text()

    def function(name):
        start = source.index(f"        function {name}(")
        end = source.find("        function ", start + 1)
        return source[start:end]

    script = "\n".join(function(name) for name in (
        "_emptyFileIndex", "_addMapSet", "_finalizeMapSetNumeric", "_bwTagToNumber",
        "buildFileIndexFromManifest", "buildPlotRequests"))
    script += """
const expectedPlotAxisContractVersion = '2026-08-v2';
const scalarLabel = x => String(x);
const legacyScalarTag = x => String(x).replace('.', 'p');
const scenarioIdCurrent = () => 'hetero_winner_spa';
const slugCurrent = scenarioIdCurrent;
const sampleCurrent = () => 500;
const bandwidthCurrent = () => 1;
const availableMetricsForCurrentView = () => [];
let state = {viewMode: 'counterfactual'};
const plots = [
 'counterfactual_normalized_comparison_hetero_winner_spa_bw1.png',
 'counterfactual_spa_compositions_hetero_winner_spa_bw1.png',
 'counterfactual_all_mechanisms_hetero_winner_spa_bw1_mass_pessimistic.png'
];
state.fileIndex = buildFileIndexFromManifest({plot_axis_contract_version: expectedPlotAxisContractVersion, counterfactual_plots: plots});
const current = buildPlotRequests().map(x => x.filenameCandidates[0]);
const bandwidths = state.fileIndex.counterfactualBwsByScenario.get('hetero_winner_spa');
state.fileIndex = buildFileIndexFromManifest({plot_axis_contract_version: expectedPlotAxisContractVersion, counterfactual_plots: [plots[2]]});
const legacy = buildPlotRequests().map(x => x.filenameCandidates[0]);
process.stdout.write(JSON.stringify({current, legacy, bandwidths}));
"""
    result = subprocess.run([node, "-e", script], check=True, capture_output=True, text=True)
    data = json.loads(result.stdout)
    assert len(data["current"]) == 2
    assert all("all_mechanisms" not in filename for filename in data["current"])
    assert data["bandwidths"] == [1]
    assert "counterfactual_all_mechanisms_hetero_winner_spa_bw1_mass_pessimistic.png" in data["legacy"]
