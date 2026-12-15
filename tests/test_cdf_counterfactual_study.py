import json

import numpy as np
import pandas as pd
import pytest

import heterogeneous_auctions.simulation.cdf_counterfactual_study as study


def references():
    return {"support": [0, 1], "compositions": {"baseline": (3, 2), "add_type1": (4, 2),
            "add_type2": (3, 3)}, "spa": {"baseline": .7, "add_type1": .75, "add_type2": .75}, "fpa": .6}


def seed_record(size, seed):
    row = {"L": size, "seed": seed, "fpa": .6, "fit_error": "", "density_error": ""}
    row.update({f"{c}__{m}": .5+seed*.001 for c in references()["compositions"] for m in study.METHODS})
    return row


def test_summary_matches_all_fifteen_outcomes_and_retains_per_method_counts():
    records = pd.DataFrame([seed_record(500, seed) for seed in (1, 2, 3)])
    records.loc[1, "add_type2__normalize"] = np.nan
    result = study.summarize_study(records, references())
    matched = result[result["sample"] == "matched"]
    assert set(matched.valid) == {2}
    assert set(matched.attempted) == {3}
    assert set(matched[matched.method != "fpa"]["mean"]) == {.502}
    own = result[result["sample"] == "all_valid"]
    assert own[(own.method == "pessimistic") & (own.composition == "baseline")].valid.item() == 3
    assert own[(own.method == "normalize") & (own.composition == "add_type2")].valid.item() == 2


def test_analyze_preserves_original_estimates_and_summary_bytes(tmp_path, monkeypatch):
    """CSV parsing must not move saved numbers or invalidate numerical-audit hashes."""
    monkeypatch.setattr(study, "scientific_configuration", lambda obj: {"dgp": "test"})
    monkeypatch.setattr(study, "implementation_provenance", lambda *obj: {"source": "fixed"})
    monkeypatch.setattr(study, "population_references", lambda dgp: references())

    def draw(job):
        size, seed = job
        row = seed_record(size, seed)
        row.update({f"{c}__{m}": .12345678901234568 + seed / 10000
                    for c in references()["compositions"] for m in study.METHODS})
        return row

    monkeypatch.setattr(study, "_study_seed", draw)
    config = study.CDFCounterfactualStudyConfig(l_values=(500,), n_sims=3, checkpoint_size=2)
    study.run_cdf_counterfactual_study(None, config, tmp_path)
    before = {path.name: path.read_bytes() for path in tmp_path.glob("*.csv")}
    monkeypatch.setattr(study, "_study_seed", lambda job: pytest.fail("Analysis refitted a sample"))
    study.run_cdf_counterfactual_study(None, config, tmp_path, stage="analyze")
    assert {path.name: path.read_bytes() for path in tmp_path.glob("*.csv")} == before


@pytest.mark.parametrize("kwargs", [{"n_sims": 1}, {"seed_start": -1}, {"checkpoint_size": 0},
                                    {"l_values": (500, 500)}, {"l_values": (2,)}, {"l_values": (np.inf,)}])
def test_invalid_scientific_settings_fail(kwargs):
    with pytest.raises(ValueError):
        study.CDFCounterfactualStudyConfig(**kwargs)


def test_checkpoints_analyze_only_and_producing_provenance(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "scientific_configuration", lambda obj: {"dgp": "test"})
    monkeypatch.setattr(study, "implementation_provenance", lambda *obj: {"source": "first"})
    monkeypatch.setattr(study, "population_references", lambda dgp: references())
    calls = []
    def run_seed(job):
        calls.append(job)
        return seed_record(*job)
    monkeypatch.setattr(study, "_study_seed", run_seed)
    config = study.CDFCounterfactualStudyConfig(l_values=(500, 1250), n_sims=3, seed_start=1, checkpoint_size=2)
    study.run_cdf_counterfactual_study(None, config, tmp_path, stage="compute")
    assert len(calls) == 6
    assert len(list(tmp_path.glob("batch_*.csv"))) == 4
    assert not (tmp_path/"counterfactual_summary.csv").exists()
    manifest = json.loads((tmp_path/"study_manifest.json").read_text())
    monkeypatch.setattr(study, "_study_seed", lambda job: pytest.fail("analysis sampled or fitted"))
    monkeypatch.setattr(study, "population_references", lambda dgp: pytest.fail("analysis recomputed references"))
    monkeypatch.setattr(study, "implementation_provenance", lambda *obj: {"source": "analysis"})
    summary = study.run_cdf_counterfactual_study(None, config, tmp_path, stage="analyze")
    assert len(summary) == 64
    assert json.loads((tmp_path/"study_manifest.json").read_text()) == manifest
    with pytest.raises(ValueError, match="implementation changed"):
        study.run_cdf_counterfactual_study(None, config, tmp_path, stage="compute")
    paths = study.plot_cdf_counterfactual_study(tmp_path)
    assert {p.suffix for p in paths} == {".pdf", ".png"}
    assert all(p.stat().st_size > 1000 for p in paths)
    paper_paths = study.plot_cdf_counterfactual_study(tmp_path, layout="paper")
    assert {p.name for p in paper_paths} == {"counterfactual_five_methods_paper.pdf", "counterfactual_five_methods_paper.png"}
    assert all(p.stat().st_size > 1000 for p in paper_paths)
    from PIL import Image
    with Image.open(next(p for p in paths if p.suffix == ".png")) as overview:
        assert overview.width > overview.height
    with Image.open(next(p for p in paper_paths if p.suffix == ".png")) as paper:
        assert paper.height > paper.width
    with pytest.raises(ValueError, match="layout"):
        study.plot_cdf_counterfactual_study(tmp_path, layout="unknown")
    next(tmp_path.glob("batch_*.csv")).unlink()
    with pytest.raises(FileNotFoundError):
        study.run_cdf_counterfactual_study(None, config, tmp_path, stage="analyze")


def test_comparison_preview_preserves_means_samples_and_reference_levels(tmp_path, monkeypatch):
    """Magnification changes the axis, never estimates or auction-count positions."""
    from matplotlib.figure import Figure

    refs = references()
    rows = []
    offsets = {"normalize": .1, "pessimistic": -.03, "optimistic": .02,
               "support_endpoints": -.025, "recovered_endpoints": .018}
    for size in (500, 1250):
        for seed in (1, 2, 3):
            row = seed_record(size, seed)
            for composition in refs["compositions"]:
                for method, offset in offsets.items():
                    row[f"{composition}__{method}"] = refs["spa"][composition] + offset*500/size + seed*.0003
            rows.append(row)
    # The preview must select matched summaries, not the differing all-valid ones.
    rows[-1]["add_type2__normalize"] = np.nan
    study.summarize_study(pd.DataFrame(rows), refs).to_csv(tmp_path/"counterfactual_summary.csv", index=False)
    (tmp_path/"study_manifest.json").write_text(json.dumps({"references": refs,
        "config": {"l_values": [500, 1250], "n_sims": 3}}))
    figures = []
    monkeypatch.setattr(Figure, "savefig", lambda self, *args, **kwargs: figures.append(self))
    paths = study.plot_cdf_counterfactual_study(tmp_path, layout="comparison")
    assert {p.name for p in paths} == {"counterfactual_five_methods_comparison.pdf", "counterfactual_five_methods_comparison.png"}
    figure = figures[0]
    assert all(item is figure for item in figures)
    assert len(figure.axes) == 6
    saved = pd.read_csv(tmp_path/"counterfactual_summary.csv")
    labels = {"normalize": "CDF normalized", "pessimistic": "Pessimistic", "optimistic": "Optimistic",
              "support_endpoints": "Support endpoints", "recovered_endpoints": "Recovered endpoints"}
    for i, composition in enumerate(refs["compositions"]):
        left, right = figure.axes[2*i:2*i+2]
        left_lines = {line.get_label(): line for line in left.lines}
        right_lines = {line.get_label(): line for line in right.lines}
        truth = refs["spa"][composition]
        np.testing.assert_array_equal(left_lines["True SPA: panel composition"].get_ydata(), [truth, truth])
        np.testing.assert_array_equal(right_lines["True SPA: panel composition"].get_ydata(), [0, 0])
        baseline_label = "True SPA: baseline (0.7000)"
        if composition == "baseline":
            assert baseline_label not in left_lines
            assert "Observed FPA mean" in left_lines and "True baseline FPA" in left_lines
        else:
            np.testing.assert_array_equal(left_lines[baseline_label].get_ydata(), [.7, .7])
            assert "Observed FPA mean" not in left_lines and "True baseline FPA" not in left_lines
        for method, label in labels.items():
            data = saved[(saved["sample"] == "matched") & (saved.composition == composition)
                         & (saved.method == method)].sort_values("L")
            np.testing.assert_array_equal(left_lines[label].get_xdata(), data.L.to_numpy())
            np.testing.assert_array_equal(left_lines[label].get_ydata(), data["mean"].to_numpy())
            if method != "normalize":
                np.testing.assert_array_equal(right_lines[label].get_xdata(), data.L.to_numpy())
                np.testing.assert_array_equal(right_lines[label].get_ydata(), data["mean"].to_numpy()-truth)
        assert "CDF normalized" not in right_lines
        assert not right.collections  # The error panels show means without shaded intervals.
        assert right.get_yscale() == "symlog"
        assert right.yaxis.get_transform().linthresh == 1e-4
        for lines in (left_lines, right_lines):
            assert lines["Pessimistic"].get_zorder() > lines["Support endpoints"].get_zorder()
            assert lines["Pessimistic"].get_markersize() > lines["Support endpoints"].get_markersize()
            assert lines["Pessimistic"].get_markerfacecolor() == "none"
    legend_labels = [text.get_text() for text in figure.legends[0].get_texts()]
    assert "True SPA: panel composition" in legend_labels
    assert "True SPA: baseline (0.7000)" in legend_labels


@pytest.mark.parametrize("layout", ["overview", "paper"])
def test_main_level_layouts_preserve_means_percentiles_and_benchmarks(tmp_path, monkeypatch, layout):
    """The final revenue figure exposes overlap without moving any saved data."""
    from matplotlib.figure import Figure

    refs = references()
    methods = {
        "normalize": "CDF normalized", "pessimistic": "Pessimistic",
        "optimistic": "Optimistic", "support_endpoints": "Support endpoints",
        "recovered_endpoints": "Recovered endpoints",
    }
    rows = []
    for composition, truth in refs["spa"].items():
        for index, method in enumerate(methods):
            for size, adjustment in ((500, .003), (25000, .001)):
                mean = truth + (index-2)*adjustment
                row = {"sample": "matched", "L": size, "composition": composition,
                       "method": method, "mean": mean, "p05": mean-.007-index*.001,
                       "p95": mean+.011+index*.002, "valid": 3, "attempted": 4}
                rows.append(row)
                # Deliberately different all-valid rows expose accidental
                # aggregation/filter changes in the displayed comparisons.
                rows.append({**row, "sample": "all_valid", "mean": mean+.1,
                             "p05": row["p05"]+.1, "p95": row["p95"]+.1, "valid": 4})
    for size in (500, 25000):
        rows.append({"sample": "matched", "L": size, "composition": "baseline",
                     "method": "fpa", "mean": refs["fpa"]+.002, "p05": refs["fpa"]-.01,
                     "p95": refs["fpa"]+.01, "valid": 3, "attempted": 4})
    pd.DataFrame(rows).to_csv(tmp_path/"counterfactual_summary.csv", index=False)
    (tmp_path/"study_manifest.json").write_text(json.dumps({"references": refs,
        "config": {"l_values": [500, 25000], "n_sims": 4}}))
    captured = []
    monkeypatch.setattr(Figure, "savefig", lambda self, *args, **kwargs: captured.append(self))
    study.plot_cdf_counterfactual_study(tmp_path, layout=layout)
    figure = captured[0]
    assert all(item is figure for item in captured)
    assert len(figure.axes) == 3
    saved = pd.read_csv(tmp_path/"counterfactual_summary.csv")
    matched = saved[saved["sample"] == "matched"]

    for ax, composition in zip(figure.axes, refs["compositions"]):
        lines = {line.get_label(): line for line in ax.lines}
        group = matched[matched.composition == composition]
        assert ax.get_xscale() == "log"
        assert ax.get_yscale() == "linear"
        for method, label in methods.items():
            data = group[group.method == method].sort_values("L")
            np.testing.assert_array_equal(lines[label].get_xdata(), data.L.to_numpy())
            np.testing.assert_array_equal(lines[label].get_ydata(), data["mean"].to_numpy())

        # fill_between polygons must contain exactly the saved percentile
        # endpoints at their original sample sizes, regardless of draw order.
        actual_bands = [np.unique(path.vertices, axis=0)
                        for collection in ax.collections for path in collection.get_paths()]
        expected_bands = []
        for method in methods:
            data = group[group.method == method].sort_values("L")
            expected_bands.append(np.unique(np.vstack((
                np.column_stack((data.L, data.p05)),
                np.column_stack((data.L, data.p95)),
            )), axis=0))
        assert len(actual_bands) == len(expected_bands) == 5
        for expected in expected_bands:
            assert sum(np.array_equal(actual, expected) for actual in actual_bands) == 1

        truth = refs["spa"][composition]
        np.testing.assert_array_equal(lines["True SPA revenue"].get_ydata(), [truth, truth])
        annotations = "\n".join(text.get_text() for text in ax.texts)
        assert f"True SPA {truth:.4f}" in annotations
        if composition == "baseline":
            assert "True baseline SPA" not in lines
            np.testing.assert_array_equal(lines["True baseline FPA"].get_ydata(), [refs["fpa"]]*2)
            assert f"True FPA {refs['fpa']:.4f}" in annotations
            fpa = group[group.method == "fpa"].sort_values("L")
            np.testing.assert_array_equal(lines["Observed FPA mean"].get_xdata(), fpa.L.to_numpy())
            np.testing.assert_array_equal(lines["Observed FPA mean"].get_ydata(), fpa["mean"].to_numpy())
        else:
            np.testing.assert_array_equal(lines["True baseline SPA"].get_ydata(), [refs["spa"]["baseline"]]*2)
            assert f"Baseline SPA {refs['spa']['baseline']:.4f}" in annotations
            assert "True baseline FPA" not in lines and "Observed FPA mean" not in lines
        pessimistic = lines["Pessimistic"]
        assert pessimistic.get_marker() == "v" and pessimistic.get_markerfacecolor() == "none"
        assert pessimistic.get_markersize() > lines["Support endpoints"].get_markersize()
        assert pessimistic.get_zorder() > max(lines[label].get_zorder()
                                            for label in ("Support endpoints", "Recovered endpoints"))

    assert len(figure.legends) == 1
    legend_labels = {text.get_text() for text in figure.legends[0].get_texts()}
    assert legend_labels == {*methods.values(), "Observed FPA mean"}
