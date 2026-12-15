import json

import numpy as np
import pandas as pd
import pytest

from heterogeneous_auctions.simulation.paper_reporting import (
    SYMMETRY_CELLS,
    build_paper_report,
    cdf_paper_statistics,
    density_paper_statistics,
)
from heterogeneous_auctions.simulation.cdf_counterfactuals import CDF_METHODS
from heterogeneous_auctions.simulation import scenario_pipeline


def density_tables():
    summary, curves = [], []
    for i, (_, _, scenario, group) in enumerate(SYMMETRY_CELLS):
        common = dict(scenario_id=scenario, type_label=group, L=5000, bandwidth_scalar=1.0)
        summary.append(
            dict(
                common,
                weighted_mean_mse=float(i + 1),
                n_sims=4,
                seed_start=1,
                seed_end=4,
                median_trim_pseudo_low_padded=0.2 + i * 0.01,
                median_trim_pseudo_high_padded=2.0,
                empirical_type1_win_share_mean=0.6 if "placebo" in scenario else 0.426,
            )
        )
        # Constant weighted error: lower-tail share is exactly interval length / support length.
        for x in (0.0, 0.1, 0.4, 0.8, 2.4, 2.6):
            curves.append(
                dict(
                    common,
                    pseudo_value=x,
                    true_density=1.0,
                    mse=float(i + 1),
                    density_mean=0.8,
                    density_median=0.9,
                    density_p5=0.5,
                    density_p95=1.3,
                )
            )
    return pd.DataFrame(summary), pd.DataFrame(curves)


def test_density_statistics_select_correct_targets_and_interpolate_cutoffs():
    summary, curves = density_tables()
    table, prose = density_paper_statistics(summary, curves)
    np.testing.assert_array_equal(table.weighted_mse, [1, 2, 3, 4, 5, 6])
    np.testing.assert_allclose(table.lower_tail_error_share, (0.5 - 0.05) / (2.5 - 0.05))
    assert prose["f1_pooling_reduction_percent"] == 50
    assert prose["f1_asymmetry_change_percent"] == 50
    assert prose["f2_pooling_reduction_percent"] == pytest.approx(20)
    assert table.iloc[4].type_label == "type_2"
    with pytest.raises(ValueError, match="Missing paper density setting"):
        density_paper_statistics(summary.iloc[:-1], curves)
    with pytest.raises(ValueError, match="Duplicate paper summary"):
        density_paper_statistics(pd.concat([summary, summary.iloc[:1]]), curves)
    summary.loc[0, "n_sims"] = 3
    with pytest.raises(ValueError, match="identical replication counts"):
        density_paper_statistics(summary, curves)


def test_manuscript_check_rejects_missing_density_settings_even_if_manifest_agrees(tmp_path):
    from heterogeneous_auctions import replication_reporting as reporting

    summary, curves = density_tables()
    summary['n_sims'], summary['seed_end'] = 10000, 10000
    table, prose = density_paper_statistics(summary, curves)
    root = tmp_path / 'outputs/runs/example/analysis'
    (root / 'simulation_csvs').mkdir(parents=True)
    (root / 'paper').mkdir()
    summary.to_csv(root / 'simulation_csvs/summary_metrics.csv', index=False)
    for kind in ('pointwise', 'density'):
        curves.to_csv(root / f'simulation_csvs/{kind}_metrics.csv', index=False)
    table.to_csv(root / 'paper/symmetry_statistics.csv', index=False)
    (root / 'paper/symmetry_prose_statistics.json').write_text(json.dumps(prose))
    raw = tmp_path / 'outputs/simulation_runtime/raw/runs/example/run_manifest.json'
    raw.parent.mkdir(parents=True)
    raw.write_text(json.dumps({'configuration': {'grid_size': 6, 'scenario_settings': {
        name: [[5000, 1.]] for name in summary.scenario_id.unique()}}}))
    checks = reporting._Checks('')
    reporting._density_export_checks(checks, root)
    assert [row['id'] for row in checks.checks if row['status'] != 'pass'] == ['simulation.all_density_settings']


def cdf_fixture():
    refs = {
        "compositions": {"baseline": [3, 2], "add_type1": [4, 2], "add_type2": [3, 3]},
        "spa": dict(baseline=1.5, add_type1=1.5, add_type2=1.5),
    }
    diag = {
        method: {
            group: dict(
                finite_mass=0.8,
                lower_infinite_mass=0.1,
                upper_infinite_mass=0.1,
                lower_tail_mass=0.15,
                upper_tail_mass=0.12,
                retained_mass=0.73,
            )
            for group in ("type1", "type2")
        }
        for method in CDF_METHODS
    }
    rows = []
    for seed in range(1, 4):
        row = dict(L=500, seed=seed, diagnostics=json.dumps(diag))
        for composition in refs["compositions"]:
            row.update(
                {
                    f"{composition}__{method}": value
                    for method, value in dict(
                        normalize=2.0,
                        pessimistic=1.0,
                        optimistic=1.8 if seed == 1 else 1.2,
                        support_endpoints=1.1,
                        recovered_endpoints=1.3,
                    ).items()
                }
            )
        rows.append(row)
    rows[2]["add_type2__normalize"] = np.nan  # excludes this seed from every comparison
    return pd.DataFrame(rows), refs


def test_cdf_report_uses_exact_same_matched_samples_and_preserves_failures():
    records, refs = cdf_fixture()
    stats, tails = cdf_paper_statistics(records, refs)
    assert stats.matched_valid.tolist() == [2, 2, 2]
    assert stats.attempted.tolist() == [3, 3, 3]
    np.testing.assert_allclose(stats.mean_completion_width, 0.5)
    assert stats.bracketing_count.tolist() == [1, 1, 1]
    assert stats.normalized_outside_completion_count.tolist() == [2, 2, 2]
    np.testing.assert_allclose(tails.mean_retained_mass, 0.73)
    with pytest.raises(ValueError, match="Duplicate sample-size"):
        cdf_paper_statistics(pd.concat([records, records.iloc[:1]]), refs)
    records.loc[0, "baseline__optimistic"] = 0.5
    with pytest.raises(ValueError, match="Pessimistic revenue exceeds"):
        cdf_paper_statistics(records, refs)


def test_report_builds_table_appendix_and_hashed_mapping(tmp_path):
    summary, curves = density_tables()
    folder = tmp_path / "simulation_csvs"
    folder.mkdir()
    for table, name in ((summary, "summary"), (curves, "pointwise"), (curves, "density")):
        table.to_csv(folder / f"{name}_metrics.csv", index=False)
    path = build_paper_report(tmp_path)
    manifest = json.loads(path.read_text())
    assert len(manifest["inputs"]) == 3
    assert all(len(item["sha256"]) == 64 for item in manifest["inputs"] + manifest["artifacts"])
    assert (tmp_path / "paper/symmetry_table.tex").read_text().count(" & ") == 8
    assert (tmp_path / "paper/density_winner_only_asymmetry_comparison_L5000_bw1.png").exists()
    with pytest.raises(FileNotFoundError, match="Missing required paper figure"):
        build_paper_report(tmp_path, require_paper_figures=True)


def test_cdf_only_report_does_not_require_density(tmp_path):
    records, refs = cdf_fixture()
    cdf = tmp_path / "counterfactuals/cdf_study"
    cdf.mkdir(parents=True)
    records.to_csv(cdf / "counterfactual_estimates.csv", index=False)
    (cdf / "study_manifest.json").write_text(
        json.dumps({"references": refs, "config": {"n_sims": 3, "seed_start": 1, "l_values": [500]}})
    )
    manifest = json.loads(build_paper_report(tmp_path, include_density=False, cdf_study_dir=cdf).read_text())
    assert manifest["includes_cdf"] and not manifest["includes_density"]
    assert (tmp_path / "paper/cdf_completion_statistics.csv").exists()


def test_extra_benchmarks_do_not_expand_the_full_bandwidth_grid(tmp_path, monkeypatch):
    calls = []

    def run(**kwargs):
        calls.append((kwargs["scenario_id"], kwargs["L"], kwargs["bandwidth_scalar"]))
        return scenario_pipeline._empty_tables()

    monkeypatch.setattr(scenario_pipeline, "scenario_runner", run)
    scenario_pipeline.scenario_orchestrator(
        {"hetero_winner": {}, "homo_f2_winner": {}},
        [500, 5000],
        [0.5, 1, 2],
        2,
        raw_batch_dir=tmp_path,
        stage="compute",
        scenario_l_values={"homo_f2_winner": [5000]},
        scenario_bandwidth_factors={"homo_f2_winner": [1.0]},
    )
    assert len(calls) == 7
    assert calls[-1] == ("homo_f2_winner", 5000, 1.0)


def test_appendix_preserves_saved_curves_and_never_clips_larger_later_panel(tmp_path, monkeypatch):
    from matplotlib.figure import Figure
    from heterogeneous_auctions.simulation.paper_reporting import plot_symmetry_comparison

    summary, curves = density_tables()
    curves.loc[curves.scenario_id.eq("hetero_winner"), "density_p95"] = 5.0
    stats, _ = density_paper_statistics(summary, curves)
    captured = []
    monkeypatch.setattr(Figure, "savefig", lambda fig, *args, **kwargs: captured.append(fig))
    plot_symmetry_comparison(curves, stats, tmp_path)
    assert len(captured) == 2
    for ax, (_, _, scenario, group) in zip(captured[0].axes, SYMMETRY_CELLS[:3]):
        source = curves[curves.scenario_id.eq(scenario) & curves.type_label.eq(group)]
        np.testing.assert_array_equal(ax.lines[0].get_xdata(), source.pseudo_value)
        np.testing.assert_array_equal(ax.lines[0].get_ydata(), source.density_median)
        np.testing.assert_array_equal(ax.lines[1].get_ydata(), source.density_mean)
        assert ax.get_ylim()[1] > source.density_p95.max()


def test_report_rejects_missing_cdf_seeds_from_declared_manifest(tmp_path):
    records, refs = cdf_fixture()
    records.iloc[:2].to_csv(tmp_path / "counterfactual_estimates.csv", index=False)
    (tmp_path / "study_manifest.json").write_text(
        json.dumps({"references": refs, "config": {"n_sims": 3, "seed_start": 1, "l_values": [500]}})
    )
    with pytest.raises(ValueError, match="manifest seed grid"):
        build_paper_report(tmp_path, include_density=False, cdf_study_dir=tmp_path)


def test_incomplete_numerical_audit_is_not_advertised_as_verified(tmp_path):
    records, refs = cdf_fixture()
    records.to_csv(tmp_path / "counterfactual_estimates.csv", index=False)
    (tmp_path / "study_manifest.json").write_text(
        json.dumps({"references": refs, "config": {"n_sims": 3, "seed_start": 1, "l_values": [500]}})
    )
    folder = tmp_path / "numerical_audit"
    folder.mkdir()
    (folder / "grid_audit.json").write_text(json.dumps({"complete": False}))
    with pytest.raises(ValueError, match="Numerical audit is incomplete"):
        build_paper_report(tmp_path, include_density=False, cdf_study_dir=tmp_path)
